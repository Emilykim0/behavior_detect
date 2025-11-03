#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, shlex, subprocess, re, tempfile
from pathlib import Path
from typing import List, Tuple

PERSONS_ALL = [f"P{i:03d}" for i in range(1, 51)]

# actionType -> A코드
TYPE2A = {
    "ABNOR_W": "A056",  # walking / wandering
    "ABNOR_H": "A053",  # falling
    # "M_I_005": "A057",  # sleeping/lying
}

# 클래스별 디렉토리 이름 규칙
CLASS_DIRS = {
    "walking":  {"video": "walking_video",  "ann": "walking_ann"},
    "falldown": {"video": "falldown_video", "ann": "falldown_ann"},
    # "sleeping": {"video": "sleep_video",    "ann": "sleep_ann"},
}

# 클래스별 패딩 (초 단위)
CLASS_PADDING = {
    "walking": {"before": 0, "after": 0},
    "falldown": {"before": 3, "after": 2},  # 낙상: 앞 3초 뒤 1초
    # "sleeping": {"before": 0, "after": 0},
}

def run(cmd: str) -> str:
    p = subprocess.run(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print(p.stdout); raise RuntimeError(f"Command failed: {cmd}")
    return p.stdout

def ffprobe_duration(p: Path) -> float:
    out = run(f'ffprobe -v error -show_entries format=duration -of default=nk=1:nw=1 "{p}"').strip()
    try: return float(out)
    except: return 0.0

def ffprobe_fps(p: Path) -> float:
    s = run(f'ffprobe -v 0 -select_streams v:0 -show_entries stream=r_frame_rate -of default=nk=1:nw=1 "{p}"').strip()
    if "/" in s:
        a, b = s.split("/")
        try: return float(a)/float(b)
        except: pass
    try: return float(s)
    except: return 0.0

def ffprobe_wh(p: Path) -> tuple[int,int]:
    out = run(f'ffprobe -v error -select_streams v:0 -show_entries stream=width,height '
              f'-of csv=p=0:s=x "{p}"').strip()
    try:
        w, h = out.split('x')
        return int(w), int(h)
    except:
        return 1920, 1080

def load_activitynet(apath: Path) -> Tuple[str, List[Tuple[str,float,float]]]:
    db = json.loads(apath.read_text(encoding="utf-8"))["database"]
    vid = next(iter(db.keys()))
    segs=[]
    for a in db[vid].get("annotations", []):
        lab = str(a.get("label","")); t0,t1 = a.get("segment",[0.0,0.0])
        try:
            t0,t1=float(t0),float(t1)
        except:
            continue
        if t1>t0: segs.append((lab,t0,t1))
    segs.sort(key=lambda x:x[1])
    return vid,segs

def save_activitynet(video_id: str, segs: List[Tuple[str,float,float]], outp: Path, subset="training"):
    out = {"database": {video_id: {"subset": subset,
           "annotations":[{"label":lab,"segment":[float(t0),float(t1)]} for lab,t0,t1 in segs]}}}
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

def parse_senior_json(jpath: Path) -> Tuple[float, List[Tuple[float,float,str]]]:
    d = json.loads(jpath.read_text(encoding="utf-8"))
    ann = d.get("annotations", {})
    fps = ann.get("fps", 0.0)
    try: fps = float(fps)
    except: fps = 0.0
    objs = ann.get("object", []) or []
    ff = []
    for o in objs:
        sf, ef = o.get("startFrame"), o.get("endFrame")
        at = (o.get("actionType") or "").strip()  # actionType 사용
        if sf is None or ef is None:
            continue
        try:
            sf, ef = float(sf), float(ef)
        except:
            continue
        if at:  # actionType이 있을 때만 추가
            ff.append((sf, ef, at))
    return fps, ff

def frames_to_seconds(ff: List[Tuple[float,float,str]], fps_json: float, fps_fallback: float) -> List[Tuple[float,float,str]]:
    fps = fps_json if fps_json and fps_json>0 else fps_fallback
    out=[]
    if fps <= 0:
        return out
    for sf,ef,key in ff:
        t0,t1 = sf/fps, ef/fps
        a = TYPE2A.get(key)
        if a and t1>t0: out.append((t0,t1,a))
    return out

def sorted_natural(lst: List[Path]) -> List[Path]:
    def key(p: Path):
        s = p.stem.lower()
        nums = re.findall(r"\d+", s)
        return (s, int(nums[-1]) if nums else -1)
    return sorted(lst, key=key)

def pick_video_json_by_pid_split(root: Path, cls: str, pid: str) -> tuple[Path, Path] | None:
    vid_dir = root / CLASS_DIRS[cls]["video"]
    ann_dir = root / CLASS_DIRS[cls]["ann"]
    idx = int(pid[1:]) - 1

    vlist = sorted_natural(list(vid_dir.glob("*.mp4")))
    if idx >= len(vlist):
        return None
    v = vlist[idx]

    j = ann_dir / (v.stem + ".json")
    if not j.exists():
        cand = list(ann_dir.glob(v.stem + "*.json"))
        if not cand:
            return None
        j = cand[0]
    return v, j

def trim_segments_from_video(video: Path, segments: List[Tuple[float,float,str]], 
                             target_fps: float, target_wh: tuple[int,int],
                             padding_before: float = 0, padding_after: float = 0) -> Tuple[Path, List[Tuple[float,float,str]]]:
    """
    segments 구간만 video에서 추출해서 하나의 클립으로 concat.
    padding_before/after: 각 segment 앞뒤로 추가할 시간(초)
    반환: (trimmed_video_path, adjusted_segments)
    adjusted_segments: 새로운 클립 내에서의 상대 시간 (패딩 포함)
    """
    if not segments:
        return None, []
    
    tw, th = target_wh
    tmpdir = Path(tempfile.mkdtemp())
    video_dur = ffprobe_duration(video)
    
    # 각 segment를 개별 클립으로 추출 (패딩 적용)
    clips = []
    clip_infos = []  # (원본 t0, 원본 t1, 클립 시작, 클립 끝, a코드)
    
    for i, (t0, t1, a) in enumerate(segments):
        # 패딩 적용하되 영상 범위 내로 제한
        clip_start = max(0, t0 - padding_before)
        clip_end = min(video_dur, t1 + padding_after)
        clip_dur = clip_end - clip_start
        
        if clip_dur <= 0:
            continue
            
        clip = tmpdir / f"clip_{i:03d}.mp4"
        cmd = (
            f'ffmpeg -y -ss {clip_start} -t {clip_dur} -i "{video}" '
            f'-vf "fps={int(target_fps)},scale={tw}:{th}:force_original_aspect_ratio=decrease,'
            f'setsar=1,pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:color=black" '
            f'-c:v libx264 -preset veryfast -crf 22 -an "{clip}"'
        )
        run(cmd)
        clips.append(clip)
        clip_infos.append((t0, t1, clip_start, clip_end, a))
    
    if not clips:
        return None, []
    
    # 클립들을 concat
    concat_file = tmpdir / "concat.txt"
    with open(concat_file, 'w') as f:
        for clip in clips:
            f.write(f"file '{clip.absolute()}'\n")
    
    output = tmpdir / "trimmed.mp4"
    cmd = f'ffmpeg -y -f concat -safe 0 -i "{concat_file}" -c copy "{output}"'
    run(cmd)
    
    # adjusted segments 계산 (클립 내 상대 시간)
    # 원본 segment 위치를 패딩 포함된 클립 내 위치로 변환
    adjusted = []
    offset = 0.0
    for orig_t0, orig_t1, clip_start, clip_end, a in clip_infos:
        # 클립 내에서 실제 segment의 상대 위치
        seg_start_in_clip = orig_t0 - clip_start
        seg_end_in_clip = orig_t1 - clip_start
        
        # 전체 concat된 영상에서의 절대 위치
        adjusted.append((offset + seg_start_in_clip, offset + seg_end_in_clip, a))
        
        offset += (clip_end - clip_start)
    
    return output, adjusted

def concat_reencode_30(out: Path, parts: List[Path], target_fps=30.0):
    out.parent.mkdir(parents=True, exist_ok=True)
    tw, th = ffprobe_wh(parts[0])
    inputs = " ".join([f'-i "{p}"' for p in parts])
    n = len(parts)
    
    vnorms = []
    for i in range(n):
        vnorms.append(
            f'[{i}:v]fps={int(target_fps)},'
            f'scale={tw}:{th}:force_original_aspect_ratio=decrease:eval=frame,'
            f'setsar=1,'
            f'pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:color=black'
            f'[v{i}]'
        )
    vnorm = ";".join(vnorms)
    vrefs = "".join([f'[v{i}]' for i in range(n)])
    
    vf = f'{vnorm};{vrefs}concat=n={n}:v=1:a=0[v]'
    cmd = (
        f'ffmpeg -y {inputs} -filter_complex "{vf}" '
        f'-map "[v]" -c:v libx264 -preset veryfast -crf 22 -pix_fmt yuv420p '
        f'-movflags +faststart "{out}"'
    )
    run(cmd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etri-root", required=True)
    ap.add_argument("--senior-root", required=True)
    ap.add_argument("--which", choices=["mixed","scenario"], default="scenario")
    ap.add_argument("--persons", nargs="+", default=["P001"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--target-fps", type=float, default=30.0)
    ap.add_argument("--subset", default="training")
    ap.add_argument("--suffix", default="PLUS_SENIOR")
    args = ap.parse_args()

    etri = Path(args.etri_root)
    senior = Path(args.senior_root)
    kind = "MIXED" if args.which=="mixed" else "SCENARIO"
    persons = PERSONS_ALL if args.all else args.persons

    ok=0
    for pid in persons:
        try:
            etri_mp4 = etri/"video"/f"{pid}_ETRI_{kind}.mp4"
            etri_json= etri/"ann"/f"{pid}_ETRI_{kind}.json"
            if not etri_mp4.exists() or not etri_json.exists():
                print(f"[MISS] {pid} base missing -> skip"); continue

            _, etri_segs = load_activitynet(etri_json)
            base_dur = ffprobe_duration(etri_mp4)
            target_wh = ffprobe_wh(etri_mp4)

            parts = [etri_mp4]
            add_segs = []
            t_offset = base_dur

            for cls in ["walking", "falldown"]:
                if cls == "walking":
                    # 1) walking: ann 안 씀. 비디오 "그대로" 이어붙이고, A056 라벨을 전체 길이로 부여
                    pair = pick_video_json_by_pid_split(senior, "walking", pid)
                    if not pair:
                        print(f"[WARN] {pid} walking: video not found -> skip")
                        continue

                    w_video, _unused_json = pair
                    w_dur = ffprobe_duration(w_video)
                    if w_dur <= 0:
                        print(f"[WARN] {pid} walking: invalid duration -> skip")
                        continue

                    # 영상 붙이기
                    parts.append(w_video)
                    # 어노테이션: A056 (walking) 를 현재 t_offset부터 w_dur 만큼
                    add_segs.append((TYPE2A["ABNOR_W"], t_offset, t_offset + w_dur))
                    print(f"[WALK] {pid}: append video {w_video.name} (dur={w_dur:.2f}s) "
                        f"and add A056 [{t_offset:.2f}, {t_offset + w_dur:.2f}]")

                    # 다음 파트 시작 오프셋 갱신
                    t_offset += w_dur
                    continue  # walking 처리 종료

                # 2) falling: ann을 사용해서 해당 구간만 trim하여 붙임 (기존 로직)
                pair = pick_video_json_by_pid_split(senior, cls, pid)
                if not pair:
                    print(f"[WARN] {pid} {cls}: video/json pair not found -> skip")
                    continue

                v, j = pair
                print(f"[PAIR] {pid} {cls}: {v.name} + {j.name}")

                fps_json, ff = parse_senior_json(j)
                fps_fb = ffprobe_fps(v) or args.target_fps
                segs_sec = frames_to_seconds(ff, fps_json, fps_fb)

                if not segs_sec:
                    print(f"[SKIP] {pid} {cls}: no valid segments")
                    continue

                padding = CLASS_PADDING.get(cls, {"before": 0, "after": 0})
                trimmed_video, adjusted_segs = trim_segments_from_video(
                    v, segs_sec, args.target_fps, target_wh,
                    padding_before=padding["before"],
                    padding_after=padding["after"]
                )
                if trimmed_video is None:
                    continue

                for rel_t0, rel_t1, a in adjusted_segs:
                    add_segs.append((a, rel_t0 + t_offset, rel_t1 + t_offset))

                t_offset += ffprobe_duration(trimmed_video)
                parts.append(trimmed_video)

            # 비디오 concat
            out_mp4 = etri/"video"/f"{pid}_ETRI_{kind}_{args.suffix}.mp4"
            concat_reencode_30(out_mp4, parts, target_fps=args.target_fps)

            # ann 저장
            final_segs = etri_segs + add_segs
            vid_id = f"{pid}_ETRI_{kind}_{args.suffix}"
            out_json = etri/"ann"/f"{vid_id}.json"
            save_activitynet(vid_id, final_segs, out_json, subset=args.subset)

            print(f"[OK] {pid} -> {out_mp4.name}, total_segs={len(final_segs)}")
            ok += 1
        except Exception as e:
            import traceback
            print(f"[ERR] {pid}: {e}")
            traceback.print_exc()
    print(f"[SUMMARY] {ok}/{len(persons)} done")

if __name__ == "__main__":
    main()