#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# build_etri_concat_v2.py
"""
ETRI: 지정된 시나리오 액션 10개(A001,A003,A041,A042,A043,A048,A032,A033,A053,A031)만
해당 G/C 파일을 정확히 찾아 순서대로 이어붙이고 ActivityNet JSON을 생성.

출력 베이스: ../../Behavior_detection/pre_test/data_raw/eldery_activity/
  - video/P001_ETRI_SCENARIO.mp4
  - ann/P001_ETRI_SCENARIO.json

필요: ffmpeg, ffprobe
"""

import argparse, json, subprocess, shlex
from pathlib import Path
from typing import Optional, List, Tuple, Dict

# --------- 출력 베이스 ---------
OUT_BASE_DEFAULT = "../../Behavior_detection/pre_test/data_raw/eldery_activity/"

# --------- 사람 ID 범위 ---------
PERSONS_ALL = [f"P{i:03d}" for i in range(1, 51)]  # P001~P050

# --------- 시나리오 액션 (순서 고정) ---------
SCENARIO_ACTIONS = [
    "A001",  # eating food with a fork
    "A003",  # taking medicine
    "A041",  # doing freehand exercise
    # "A042",  # doing neck roll exercise
    "A043",  # massaging a shoulder oneself
    "A048",  # fighting each other
    "A032",  # reading a book
    "A033",  # reading a newspaper
    "A053",  # fallen on the floor -> "A057"
    "A031",  # using a remote control
]


# --------- 액션별 G/C 매핑 ---------
def build_action_gc_map() -> Dict[str, Tuple[str, str]]:
    M: Dict[str, Tuple[str, str]] = {}
    for aid in SCENARIO_ACTIONS:
        if aid == "A053":
            M[aid] = ("G002", "C008")   # A053은 G002-C008 사용
        else:
            M[aid] = ("G001", "C008")
    return M


ACTION_GC = build_action_gc_map()

# # ---------- 사람-액션별 G/C 예외 오버라이드 ----------
# def build_override_gc() -> Dict[Tuple[str, str], Tuple[str, str]]:
#     overrides: Dict[Tuple[str, str], Tuple[str, str]] = {}
    
#     # 기존 예외
#     overrides[("P036", "A031")] = ("G002", "C008")
#     overrides[("P037", "A048")] = ("G002", "C008")
    
#     # A053 (Sleeping) 예외
#     for p in ["P005", "P006", "P010"]:
#         overrides[(p, "A053")] = ("G002", "C004")
#     for p in ["P013", "P015", "P025"]:
#         overrides[(p, "A053")] = ("G003", "C002")
    
#     # A032, A033 (Reading) 예외
#     for p in ["P030", "P032", "P033"]:
#         overrides[(p, "A032")] = ("G001", "C002")
#         overrides[(p, "A033")] = ("G001", "C002")
    
#     for i in range(37, 51):  # P037~P050
#         p = f"P{i:03d}"
#         overrides[(p, "A032")] = ("G002", "C008")
#         overrides[(p, "A033")] = ("G002", "C008")
    
#     for p in ["P039", "P041", "P044"]:
#         overrides[(p, "A033")] = ("G002", "C002")

#     # P047 A033 추가 예외
#     overrides[("P047", "A033")] = ("G003", "C002")
    
#     # P042 A031 추가 예외
#     overrides[("P042", "A031")] = ("G002", "C008")
    
#     # A048 (Fighting) 예외
#     for i in range(40, 51):  # P040~P050
#         p = f"P{i:03d}"
#         overrides[(p, "A048")] = ("G001", "C005")
    
#     # A041 (Exercise) 예외
#     for i in range(11, 51):  # P011~P050
#         p = f"P{i:03d}"
#         overrides[(p, "A041")] = ("G003", "C006")
    
#     # ========== 새로 추가: A001 (Eating) 예외 ==========
#     for p in ["P002", "P008", "P018", "P028", "P030", "P033", "P035", "P037", "P044"]:
#         overrides[(p, "A001")] = ("G004", "C006")
#     overrides[("P034", "A001")] = ("G003", "C006")
#     overrides[("P038", "A001")] = ("G004", "C002")
    
#     # ========== 새로 추가: A041 (Exercise) 추가 예외 ==========
#     overrides[("P040", "A041")] = ("G002", "C006")
#     overrides[("P041", "A041")] = ("G002", "C006")
#     overrides[("P042", "A041")] = ("G001", "C006")

#     # A042, A043 예외 (P011~P029는 G003-C006, P030~P050은 G002-C008)
#     for i in range(11, 30):  # P011~P029
#         p = f"P{i:03d}"
#         overrides[(p, "A043")] = ("G003", "C006")

#     for i in range(30, 51):  # P030~P050
#         p = f"P{i:03d}"
#         overrides[(p, "A043")] = ("G002", "C008")
    
#     # ========== 새로 추가: A043 추가 예외 ==========
#     for p in ["P040", "P044", "P045", "P046", "P047"]:
#         overrides[(p, "A043")] = ("G002", "C006")
#     overrides[("P041", "A043")] = ("G001", "C008")
#     overrides[("P042", "A043")] = ("G001", "C006")
    
#     # A003 (Medication) 예외
#     for i in range(22, 51):  # P022~P050
#         p = f"P{i:03d}"
#         overrides[(p, "A003")] = ("G004", "C002")
    
#     return overrides


# ---------- 사람-액션별 G/C 예외 오버라이드 ----------
def build_override_gc() -> Dict[Tuple[str, str], Tuple[str, str]]:
    overrides: Dict[Tuple[str, str], Tuple[str, str]] = {}
    
    # 기존 예외
    overrides[("P036", "A031")] = ("G002", "C008")
    overrides[("P037", "A048")] = ("G002", "C008")
    
    # A053 (Sleeping) 예외
    for p in ["P005", "P006", "P010"]:
        overrides[(p, "A053")] = ("G002", "C004")
    for p in ["P013", "P015", "P025"]:
        overrides[(p, "A053")] = ("G003", "C002")
    
    # ========== 새로 추가: A053 (Sleeping) 추가 예외 ==========
    for p in ["P016", "P017"]:
        overrides[(p, "A053")] = ("G003", "C003")
    for p in ["P031", "P033"]:
        overrides[(p, "A053")] = ("G003", "C007")
    overrides[("P034", "A053")] = ("G003", "C005")
    overrides[("P042", "A053")] = ("G002", "C007")
    
    # A032, A033 (Reading) 예외
    for p in ["P030", "P032", "P033"]:
        overrides[(p, "A032")] = ("G001", "C002")
        overrides[(p, "A033")] = ("G001", "C002")
    
    for i in range(37, 51):  # P037~P050
        p = f"P{i:03d}"
        overrides[(p, "A032")] = ("G002", "C008")
        overrides[(p, "A033")] = ("G002", "C008")
    
    for p in ["P039", "P041", "P044"]:
        overrides[(p, "A033")] = ("G002", "C002")

    # P047 A033 추가 예외
    overrides[("P047", "A033")] = ("G003", "C002")
    
    # P042 A031 추가 예외
    overrides[("P042", "A031")] = ("G002", "C008")
    
    # A048 (Fighting) 예외
    for i in range(40, 51):  # P040~P050
        p = f"P{i:03d}"
        overrides[(p, "A048")] = ("G001", "C005")
    
    # ========== 새로 추가: A048 (Fighting) 추가 예외 ==========
    for p in ["P004", "P005", "P006", "P007", "P019"]:
        overrides[(p, "A048")] = ("G001", "C006")
    overrides[("P050", "A048")] = ("G001", "C003")
    
    # A041 (Exercise) 예외
    for i in range(11, 51):  # P011~P050
        p = f"P{i:03d}"
        overrides[(p, "A041")] = ("G003", "C006")
    
    # ========== 새로 추가: A001 (Eating) 예외 ==========
    for p in ["P002", "P008", "P018", "P028", "P030", "P033", "P035", "P037", "P044"]:
        overrides[(p, "A001")] = ("G004", "C006")
    overrides[("P034", "A001")] = ("G003", "C006")
    overrides[("P038", "A001")] = ("G004", "C002")
    
    # ========== 새로 추가: A041 (Exercise) 추가 예외 ==========
    overrides[("P040", "A041")] = ("G002", "C006")
    overrides[("P041", "A041")] = ("G002", "C006")
    overrides[("P042", "A041")] = ("G001", "C006")

    # A042, A043 예외 (P011~P029는 G003-C006, P030~P050은 G002-C008)
    for i in range(11, 30):  # P011~P029
        p = f"P{i:03d}"
        overrides[(p, "A043")] = ("G003", "C006")

    for i in range(30, 51):  # P030~P050
        p = f"P{i:03d}"
        overrides[(p, "A043")] = ("G002", "C008")
    
    # ========== 새로 추가: A043 추가 예외 ==========
    for p in ["P040", "P044", "P045", "P046", "P047"]:
        overrides[(p, "A043")] = ("G002", "C006")
    overrides[("P041", "A043")] = ("G001", "C008")
    overrides[("P042", "A043")] = ("G001", "C006")
    
    # A003 (Medication) 예외
    for i in range(22, 51):  # P022~P050
        p = f"P{i:03d}"
        overrides[(p, "A003")] = ("G004", "C002")
    
    return overrides



OVERRIDE_GC = build_override_gc()
# --------------------------------------------------------

# --------- 유틸 ---------
def run(cmd: str) -> str:
    p = subprocess.run(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print(p.stdout)
        raise RuntimeError(f"Command failed: {cmd}")
    return p.stdout

def ffprobe_meta(path: Path) -> Tuple[float, float, int]:
    """(duration_sec, fps, nb_frames_est) with fallbacks"""
    dur = run(f'ffprobe -v error -show_entries format=duration -of default=nk=1:nw=1 "{path}"').strip()
    duration = float(dur) if dur else 0.0
    fps_raw = run(f'ffprobe -v 0 -select_streams v:0 -show_entries stream=r_frame_rate -of default=nk=1:nw=1 "{path}"').strip()
    if "/" in fps_raw:
        n, d = fps_raw.split("/")
        fps = float(n)/float(d) if float(d) != 0 else 30.0
    else:
        try:
            fps = float(fps_raw)
        except:
            fps = 30.0
    frames_out = run(f'ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "{path}"').strip()
    nb_frames = int(frames_out) if frames_out.isdigit() else None
    if nb_frames is None:
        nbf = run(f'ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of default=nk=1:nw=1 "{path}"').strip()
        if nbf.isdigit():
            nb_frames = int(nbf)
    if nb_frames is None:
        nb_frames = int(round(duration * fps))
    return duration, fps, nb_frames

def find_clip_exact(root: Path, pid: str, aid: str, g: str, c: str) -> Optional[Path]:
    # 재귀 검색: **/A###_P###_G###_C###.mp4
    pattern = f"**/{aid}_{pid}_{g}_{c}.mp4"
    matches = sorted(root.glob(pattern))
    return matches[0] if matches else None

def concat_ffmpeg(video_list: List[Path], out_path: Path, target_fps: float | None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flist = out_path.with_suffix(".txt")
    with flist.open("w") as f:
        for v in video_list:
            f.write(f"file '{v}'\n")
    fps_opt = f"-r {target_fps}" if target_fps else ""
    run(f'ffmpeg -y -f concat -safe 0 -i "{flist}" -c:v libx264 -preset veryfast -crf 22 {fps_opt} -c:a aac -movflags +faststart "{out_path}"')
    flist.unlink(missing_ok=True)

def build_activitynet(video_id: str, segs: List[Tuple[str, float, float]], subset: str = "training") -> dict:
    # segs: [(label(A###), t0, t1)]
    return {
        "database": {
            video_id: {
                "subset": subset,
                "annotations": [{"label": lbl, "segment": [float(t0), float(t1)]} for lbl, t0, t1 in segs],
            }
        }
    }

# --------- 메인 처리 ---------
def process_person(
    root: Path,
    pid: str,
    out_video_dir: Path,
    out_ann_dir: Path,
    subset: str,
    force_fps: float | None,
    video_id_suffix: str,
) -> bool:
    clips, segs, t = [], [], 0.0
    for aid in SCENARIO_ACTIONS:  # 순서 고정
        g, c = OVERRIDE_GC.get((pid, aid), ACTION_GC[aid])
        clip = find_clip_exact(root, pid, aid, g, c)
        if not clip:
            print(f"[MISS] {pid} {aid} ({g}-{c}) not found → skip")
            continue
        dur, fps, n = ffprobe_meta(clip)
        clips.append(clip)
        label = "A057" if aid == "A053" else aid
        segs.append((label, t, t + dur))
        t += dur

    if not clips:
        print(f"[WARN] {pid} has no scenario clips. skip person.")
        return False

    video_id = f"{pid}_ETRI_{video_id_suffix}"
    out_mp4 = out_video_dir / f"{video_id}.mp4"
    concat_ffmpeg(clips, out_mp4, force_fps)

    final_dur, final_fps, final_frames = ffprobe_meta(out_mp4)
    db = build_activitynet(video_id, segs, subset=subset)
    out_json = out_ann_dir / f"{video_id}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)

    print(f"[OK] {pid} → video:{out_mp4.name} ann:{out_json.name} | segs={len(segs)} | dur≈{final_dur:.2f}s fps≈{final_fps:.2f}")
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="ETRI root (e.g., /home/doyoung/Emily/dataset/etri-3d)")
    ap.add_argument("--outbase", default=OUT_BASE_DEFAULT, help="output base dir (creates video/ and ann/)")
    ap.add_argument("--subset", default="training")
    ap.add_argument("--force_fps", type=float, default=30.0)
    ap.add_argument("--persons", nargs="+", default=["P001"])
    ap.add_argument("--all", action="store_true", help="run for P001..P050")
    ap.add_argument("--video_id_suffix", default="SCENARIO", help="suffix in output video_id")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    outbase = Path(args.outbase).resolve()
    out_video_dir = outbase / "video"
    out_ann_dir = outbase / "ann"
    out_video_dir.mkdir(parents=True, exist_ok=True)
    out_ann_dir.mkdir(parents=True, exist_ok=True)

    persons = PERSONS_ALL if args.all else args.persons

    ok_cnt = 0
    for pid in persons:
        try:
            ok = process_person(
                root=root,
                pid=pid,
                out_video_dir=out_video_dir,
                out_ann_dir=out_ann_dir,
                subset=args.subset,
                force_fps=args.force_fps,
                video_id_suffix=args.video_id_suffix,
            )
            ok_cnt += int(ok)
        except Exception as e:
            print(f"[ERR] {pid}: {e}")

    print(f"\n[SUMMARY] done: {ok_cnt}/{len(persons)} persons")

if __name__ == "__main__":
    main()