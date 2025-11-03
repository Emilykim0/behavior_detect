#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Action Recognition Pred v4: Track-based with Fighting Validation

파이프라인:
1. Raw JSON 로드 (track별 예측 + frame_track_counts)
2. Correction (sleeping bbox + fighting 2명 체크)
3. Window 생성 (1초 윈도우 + 프레임 투표, tIoU 평가용)
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict, Tuple
import cv2
from collections import Counter, defaultdict

# ===== Zero-shot Labels =====
ZS_LABELS: List[str] = [
    # 보행
    "walking indoors",
    
    # 복약
    "holding pill bottle",
    "holding medicine container",
    "taking pills",
    "pills in hand",
    "drinking with pills",
    # "swallowing medication",
    
    # 수면
    "sleeping",
    # "lying down sleeping",
    "motionless lying",
    
    # 식사
    "eating",
    "eating with utensils",
    # "holding fork or spoon",
    "chewing food",
    "eating meal",
    
    # 운동
    "exercising",
    "freehand calisthenics",
    # "doing freehand exercise",
    "massaging own shoulder",
    # "doing neck roll exercise",
    # "head rolling",
    
    # 휴식
    "reading book",
    "reading newspaper",
    "holding remote",
    "using remote control",
    # "sitting idle",
    
    # 낙상
    "falling",
    "collapsing",
    "trip and fall",
    # "fainting collapse",
    "falling to floor",
    # "falling off bed",
    
    # 폭력
    "pushing",              
    "grabbing",            
    "shoving",              
    "punching person",    
    # "hitting",             
    "slapping",            
    # "wrestling",            
    # "aggressive contact", 
    # "aggressive hand motion",
    "aggressive gesture",
]

PERSONS_ALL = [f"P{i:03d}" for i in range(1, 51)]


# ===== 경로 유틸 =====
def build_io_paths(root: Path, pid: str, kind: str):
    """kind: 'MIXED' or 'SCENARIO'"""
    src = root / "video" / f"{pid}_ETRI_{kind}_PLUS_SENIOR.mp4"
    pred_root = root / "pred" / kind.lower()
    out_video_dir = pred_root / "video"
    out_ann_dir = pred_root / "ann"
    out_video_dir.mkdir(parents=True, exist_ok=True)
    out_ann_dir.mkdir(parents=True, exist_ok=True)
    
    out_video = out_video_dir / f"{pid}_ETRI_{kind}_PLUS_SENIOR_pred.mp4"
    out_json_raw = out_ann_dir / f"preds_{pid}_ETRI_{kind}_PLUS_SENIOR.json"
    out_json_corrected = out_ann_dir / f"preds_corrected_{pid}_ETRI_{kind}_PLUS_SENIOR.json"
    out_json_win = out_ann_dir / f"preds_win1s_{pid}_ETRI_{kind}_PLUS_SENIOR.json"
    
    return src, out_video, out_json_raw, out_json_corrected, out_json_win


# ===== ActivityNet JSON I/O =====
def load_activitynet(json_path: Path) -> Tuple[List[Dict], float]:
    """annotations 리스트 + fps 반환"""
    with json_path.open("r", encoding="utf-8") as f:
        db = json.load(f)["database"]
    vid = next(iter(db.keys()))
    annotations = db[vid]["annotations"]
    fps = db[vid].get("fps", 30.0)
    return annotations, fps


def save_activitynet(video_id: str, annotations: List[Dict], out_path: Path, subset="inference"):
    """annotations를 ActivityNet 형식으로 저장"""
    payload = {
        "database": {
            video_id: {
                "subset": subset,
                "annotations": annotations
            }
        }
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# ===== 비디오 정보 =====
def video_info(path: Path) -> Tuple[float, float, int]:
    """duration, fps, frame_count 반환"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0, 30.0, 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    dur = (n / fps) if n > 0 else 0.0
    return dur, fps, n


# ===== BBox 유틸리티 =====
def get_bbox_ratio(bbox) -> float:
    """bbox의 가로/세로 비율 반환"""
    if isinstance(bbox, list) and len(bbox) >= 4:
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
    elif isinstance(bbox, dict):
        width = bbox.get("x2", 0) - bbox.get("x1", 0)
        height = bbox.get("y2", 0) - bbox.get("y1", 0)
    else:
        return 0.0
    
    return (width / height) if height > 0 else 0.0

def correct_falling_sleeping(annotations: List[Dict]) -> List[Dict]:
    """
    [3단계] falling 후 sleeping 보정
    - falling 직후 1초 초과 sleeping → falling으로 변경
    """
    from collections import defaultdict
    
    # Track별로 분리
    track_anns = defaultdict(list)
    for ann in annotations:
        tid = ann.get('track_id', 0)
        track_anns[tid].append(ann)
    
    result = []
    
    for tid, anns in track_anns.items():
        # 시간순 정렬
        anns = sorted(anns, key=lambda x: x['segment'][0])
        
        i = 0
        while i < len(anns):
            ann = anns[i]
            
            # falling 찾기
            if ann["label"] == "falling":
                result.append(ann)
                
                # 다음이 sleeping이고 1초 초과면 falling으로 변경
                if i + 1 < len(anns):
                    next_ann = anns[i + 1]
                    t0, t1 = next_ann["segment"]
                    duration = t1 - t0
                    
                    if next_ann["label"] == "sleeping" and duration > 1.0:
                        next_ann = next_ann.copy()
                        next_ann["label"] = "falling"
                        print(f"  [CORRECT] sleeping ({duration:.1f}s) → falling (after falling, track_id={tid})")
                        result.append(next_ann)
                        i += 2
                        continue
            
            result.append(ann)
            i += 1
    
    return result

def correct_fighting_falling(annotations: List[Dict]) -> List[Dict]:
    """
    Fighting 직후의 Falling을 Fighting으로 보정
    
    규칙:
    - Fighting이 끝난 후 N초 이내에 Falling 시작
    - 같은 track_id
    - 2명 이상 장면
    """
    print("\n[Fighting-Falling Correction]")
    
    corrected = []
    THRESHOLD = 2.0  # Fighting 종료 후 2초 이내
    
    # Track별로 그룹화
    by_track = defaultdict(list)
    for ann in annotations:
        tid = ann.get('track_id')
        if tid is not None:
            by_track[tid].append(ann)
    
    # 각 track 처리
    for tid, track_anns in by_track.items():
        # 시간순 정렬
        track_anns.sort(key=lambda x: x['segment'][0])
        
        i = 0
        while i < len(track_anns):
            curr = track_anns[i]
            
            # Fighting이면
            if curr['label'] == 'fighting':
                fighting_end = curr['segment'][1]
                
                # 다음 annotations 체크
                j = i + 1
                while j < len(track_anns):
                    next_ann = track_anns[j]
                    next_start = next_ann['segment'][0]
                    
                    # Fighting 종료 후 2초 이내
                    if next_start - fighting_end <= THRESHOLD:
                        # Falling이면 Fighting으로 변경
                        if next_ann['label'] == 'falling':
                            old_segment = next_ann['segment']
                            next_ann['label'] = 'fighting'
                            print(f"  [CORRECT] Track {tid}: falling → fighting "
                                  f"[{old_segment[0]:.1f}s-{old_segment[1]:.1f}s] "
                                  f"(after fighting at {fighting_end:.1f}s)")
                            j += 1
                            continue
                        # Fighting이면 계속
                        elif next_ann['label'] == 'fighting':
                            fighting_end = next_ann['segment'][1]  # 업데이트
                            j += 1
                            continue
                        # 다른 라벨이면 중단
                        else:
                            break
                    else:
                        # 2초 넘으면 중단
                        break
            
            corrected.append(curr)
            i += 1
    
    print(f"  Corrected {sum(1 for a in corrected if a['label'] == 'fighting')} fighting segments")
    return corrected


# ===== Correction 로직 =====
def apply_corrections(annotations: List[Dict]) -> List[Dict]:
    """
    전체 보정 파이프라인
    
    1. Sleeping 강제 변환
    2. Falling-sleeping 보정
    3. Fighting-falling 보정  ← 추가!
    """
    print("\n[STEP 2/4] Applying corrections...")
    corrected = []
    processed = set()
    
    # ===== 1단계: Sleeping 강제 변환 =====
    print("  [1/3] Force sleeping for lying pose (width/height > 1.2)...")
    
    for ann in annotations:
        label = ann['label']
        bboxes = ann.get('bboxes', [])
        
        if label != 'falling' and bboxes:
            mid_bbox = bboxes[len(bboxes) // 2]
            ratio = get_bbox_ratio(mid_bbox)
            
            if ratio > 1.2:
                old_label = ann['label']
                ann['label'] = 'sleeping'
                corrected.append(ann)
                processed.add(id(ann))
                if old_label != 'sleeping':
                    print(f"  [FORCE] {old_label} → sleeping (bbox ratio {ratio:.2f}, track_id={ann.get('track_id')})")
    
    # ===== 2단계: 나머지 annotations 추가 =====
    for ann in annotations:
        if id(ann) not in processed:
            corrected.append(ann)
            processed.add(id(ann))
    
    # ===== 3단계: Falling-sleeping 보정 =====
    print("  [2/3] Correct falling-sleeping sequences...")
    corrected = correct_falling_sleeping(corrected)
    
    # ===== 4단계: Fighting-falling 보정 ← 추가! =====
    print("  [3/3] Correct fighting-falling sequences...")
    corrected = correct_fighting_falling(corrected)
    
    return corrected


# ===== Window 생성 =====
def create_1s_windows(annotations: List[Dict], duration: float, fps: float) -> List[Dict]:
    """
    1초 윈도우 + 0.5초 stride로 재분할
    각 윈도우에서 프레임별 투표 (fighting 우선 규칙)
    
    Rules:
    - 각 윈도우 = 30 프레임 (1초 @ 30fps)
    - 각 프레임마다 활성 track들의 라벨 수집
    - Fighting 우선: 한 track이라도 fighting이면 fighting
    - 그 외: 다수결 (background 제외)
    """
    print("\n[STEP 3/4] Creating 1-second windows...")
    
    windows = []
    stride = 0.25         # 0.5 -> 0.25로 수정
    window_size = 1.0
    
    t = 0.0
    while t < duration:
        t0, t1 = t, min(t + window_size, duration)
        
        # 이 윈도우에 겹치는 모든 annotation 찾기
        overlapping = []
        for ann in annotations:
            seg_t0, seg_t1 = ann['segment']
            # 시간 겹침 체크
            if max(t0, seg_t0) < min(t1, seg_t1):
                overlapping.append(ann)
        
        if not overlapping:
            t += stride
            continue
        
        # 프레임별 투표 (30 프레임)
        n_frames = int(window_size * fps)
        frame_labels = []
        
        for i in range(n_frames):
            frame_time = t0 + (i + 0.5) / fps
            
            # 현재 프레임에 활성화된 track들의 라벨
            active_labels = []
            for ann in overlapping:
                seg_t0, seg_t1 = ann['segment']
                if seg_t0 <= frame_time < seg_t1:
                    active_labels.append(ann['label'])
            
            # Fighting 우선: 한 명이라도 fighting이면 fighting
            if 'fighting' in active_labels:
                frame_labels.append('fighting')
            elif active_labels:
                # 다수결
                frame_labels.append(Counter(active_labels).most_common(1)[0][0])
            else:
                frame_labels.append('background')
        
        # 윈도우 최종 라벨: 프레임 다수결 (background 제외)
        non_bg = [lb for lb in frame_labels if lb != 'background']
        
        if non_bg:
            final_label = Counter(non_bg).most_common(1)[0][0]
            windows.append({
                "label": final_label,
                "segment": [float(t0), float(t1)]
            })
        
        t += stride
    
    print(f"  Generated {len(windows)} windows (window={window_size}s, stride={stride}s)")
    return windows


# ===== 단일 비디오 처리 =====
def do_one_video(
    src_video: Path,
    out_video: Path,
    out_json_raw: Path,
    out_json_corrected: Path,
    out_json_win: Path,
    *,
    root: Path,
    pid: str, 
    kind: str, 
    weights: str,
    device: str,
    video_classifier_model: str,
    num_samples: int,
    skip_frame: int,
    overlap: float,
    fp16: bool,
    min_seg_dur: float,
) -> bool:
    """
    1) 원본 예측 (action_recognition.py)
    2) 라벨 보정
    3) 윈도우 생성
    """
    from action_recognition import run as run_infer
    
    if not src_video.exists():
        print(f"[SKIP] source not found: {src_video}")
        return False

    try:
        # 1) 원본 예측
        print(f"[STEP 1/4] Running inference...")
        run_infer(
            weights=weights,
            device=device,
            source=str(src_video),
            output_path=str(out_video),
            crop_margin_percentage=10,
            num_video_sequence_samples=num_samples,
            skip_frame=skip_frame,
            video_cls_overlap_ratio=overlap,
            fp16=fp16,
            video_classifier_model=video_classifier_model,
            labels=ZS_LABELS,
            export_activitynet_json=str(out_json_raw),
            min_seg_dur=min_seg_dur,
            gt_json=str(root / "ann" / f"{pid}_ETRI_{kind}_PLUS_SENIOR.json"),  # ★ 추가s
        )
        print(f"[OK] Raw prediction saved: {out_json_raw.name}")

        # 2) 라벨 보정
        annotations, fps = load_activitynet(out_json_raw)
        corrected = apply_corrections(annotations)
        
        vid_id = src_video.stem
        save_activitynet(vid_id, corrected, out_json_corrected, subset="corrected")
        print(f"[OK] Corrected prediction saved: {out_json_corrected.name}")
        print(f"     Before: {len(annotations)} annotations")
        print(f"     After: {len(corrected)} annotations")

        # 3) 윈도우 생성
        dur, fps_video, _ = video_info(src_video)
        if dur <= 0:
            # fallback: 마지막 segment 기준
            dur = max([ann["segment"][1] for ann in corrected], default=0.0)
        
        windows = create_1s_windows(corrected, dur, fps)
        save_activitynet(vid_id, windows, out_json_win, subset="proposal")
        print(f"[OK] Window proposals saved: {out_json_win.name} (N={len(windows)})")
        
        print(f"\n[STEP 4/4] All done!\n")
        return True
        
    except Exception as e:
        import traceback
        print(f"[ERR] Failed: {src_video}")
        print(f"[ERR] Error: {e}")
        print(f"[ERR] Traceback:")
        traceback.print_exc()
        print()
        return False


# ===== 메인 =====
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="../../../data_raw/eldery_activity",
                    help="eldery_activity root (has video/, ann/)")
    ap.add_argument("--persons", nargs="+", default=["P001"],
                    help="list of person IDs like P001 P002 ...")
    ap.add_argument("--all-persons", action="store_true",
                    help="run for all P001..P050")
    
    # inference options
    ap.add_argument("--weights", default="yolo11x.pt")
    ap.add_argument("--device", default="")
    ap.add_argument("--video-classifier-model", default="microsoft/xclip-base-patch16-zero-shot")
    ap.add_argument("--num-video-sequence-samples", type=int, default=32)
    ap.add_argument("--skip-frame", type=int, default=1)
    ap.add_argument("--video-cls-overlap-ratio", type=float, default=0.5)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--min-seg-dur", type=float, default=0.5)
    
    args = ap.parse_args()

    root = Path(args.root).resolve()
    persons = PERSONS_ALL if args.all_persons else args.persons
    kinds = ["SCENARIO"]

    ok = 0
    total = 0
    
    print(f"{'='*70}")
    print(f"Action Recognition Prediction v4 (Track-based + Fighting Validation)")
    print(f"{'='*70}\n")
    
    for pid in persons:
        for kind in kinds:
            total += 1
            src, out_vid, out_json_raw, out_json_corrected, out_json_win = build_io_paths(root, pid, kind)
            
            print(f"{'='*70}")
            print(f"[RUN] {pid} {kind}  src={src.name}")
            print(f"{'='*70}")
            
            ok += int(
                do_one_video(
                    src, out_vid, out_json_raw, out_json_corrected, out_json_win,
                    root=root,  pid=pid, kind=kind,  # ★ 추가
                    weights=args.weights,
                    device=args.device,
                    video_classifier_model=args.video_classifier_model,
                    num_samples=args.num_video_sequence_samples,
                    skip_frame=args.skip_frame,
                    overlap=args.video_cls_overlap_ratio,
                    fp16=args.fp16,
                    min_seg_dur=args.min_seg_dur,
                )
            )

    print(f"\n{'='*70}")
    print(f"[SUMMARY] Success: {ok}/{total} jobs")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()