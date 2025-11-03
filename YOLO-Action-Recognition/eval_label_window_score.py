#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# eval_label_window_score.py
"""
Window-based Score evaluation (Macro Average)
"""

from pathlib import Path
import json
import argparse
from typing import List, Tuple, Dict
from collections import defaultdict
from datetime import datetime

# ========== CONFIG ==========
ROOT = Path("../../../data_raw/eldery_activity")
PERSONS_ALL = [f"P{i:03d}" for i in range(1, 51)]

ALL_LABELS = {
    "eating", "medication", "resting", "exercising", 
    "fighting", "falling", "walking", "sleeping"
}

# 행동 그룹 정의
DAILY_ACTIVITIES = {"eating", "medication", "sleeping", "exercising", "resting", "walking"}
ABNORMAL_ACTIVITIES = {"falling", "fighting"}

ACTION_TO_LABEL = {
    "A001": "eating",
    "A003": "medication",
    "A031": "resting",
    "A032": "resting", 
    "A033": "resting",
    "A041": "exercising",
    "A042": "exercising",
    "A043": "exercising",
    "A048": "fighting",
    "A053": "falling",
    "A056": "walking",
    "A057": "sleeping"
}

WINDOW_SIZE = 1.0
STRIDE = 0.5
TIOU_THRESHOLD = 0.5
# ============================

def load_json(path: Path) -> List[Tuple[str, float, float]]:
    """JSON에서 (label, t0, t1) 추출"""
    db = json.loads(path.read_text())["database"]
    vid = next(iter(db.keys()))
    segs = []
    for ann in db[vid]["annotations"]:
        label_raw = ann.get("label", "").strip()
        label = ACTION_TO_LABEL.get(label_raw.upper(), label_raw.lower())
        t0, t1 = float(ann["segment"][0]), float(ann["segment"][1])
        if t1 > t0:
            segs.append((label, t0, t1))
    return segs

def generate_windows(segments: List[Tuple[float, float]], window_size: float, stride: float) -> List[Tuple[float, float]]:
    """구간들을 윈도우로 분할"""
    if not segments:
        return []
    
    windows = []
    for t0, t1 in segments:
        current = t0
        while current < t1:
            win_end = min(current + window_size, t1)
            if win_end - current > 0.1:
                windows.append((current, win_end))
            current += stride
            if current >= t1:
                break
    return windows

def calculate_window_iou(win1: Tuple[float, float], win2: Tuple[float, float]) -> float:
    """두 윈도우 간 IoU 계산"""
    t0_1, t1_1 = win1
    t0_2, t1_2 = win2
    
    intersection = max(0, min(t1_1, t1_2) - max(t0_1, t0_2))
    union = max(t1_1, t1_2) - min(t0_1, t0_2)
    
    return intersection / union if union > 0 else 0.0

def match_windows(gt_windows: List[Tuple[float, float]], 
                  pred_windows: List[Tuple[float, float]],
                  threshold: float = 0.5,
                  debug: bool = False) -> Tuple[int, int]:
    """GT 윈도우와 Pred 윈도우 매칭"""
    matched_pred = set()
    matched_gt = set()
    
    for i, gt_win in enumerate(gt_windows):
        best_iou = 0
        best_pred_idx = -1
        
        for j, pred_win in enumerate(pred_windows):
            if j in matched_pred:
                continue
            iou = calculate_window_iou(gt_win, pred_win)
            if iou > best_iou:
                best_iou = iou
                best_pred_idx = j
        
        if best_iou >= threshold:
            matched_gt.add(i)
            matched_pred.add(best_pred_idx)
            if debug:
                print(f"    GT[{i}]({gt_win[0]:.1f}-{gt_win[1]:.1f}) ↔ Pred[{best_pred_idx}]({pred_windows[best_pred_idx][0]:.1f}-{pred_windows[best_pred_idx][1]:.1f}) IoU={best_iou:.3f} → Matched")
        else:
            if debug:
                print(f"    GT[{i}]({gt_win[0]:.1f}-{gt_win[1]:.1f}) 매칭 없음 (최고 IoU={best_iou:.3f}) → Unmatched")
    
    matched_count = len(matched_gt)
    unmatched_count = len(gt_windows) - matched_count
    
    return matched_count, unmatched_count
    
def evaluate_one_person(pid: str, kind: str, debug: bool = False) -> Dict[str, Dict]:
    """한 사람의 윈도우 단위 평가"""
    kind_upper = kind.upper()
    kind_lower = kind.lower()
    
    gt_dir = ROOT / "ann"
    pred_dir = ROOT / "pred" / kind_lower / "ann"
    
    gt_patterns = [f"{pid}_ETRI_{kind_upper}_PLUS_SENIOR.json", f"{pid}_ETRI_{kind_upper}.json"]
    pred_patterns = [
        f"preds_win1s_{pid}_ETRI_{kind_upper}_PLUS_SENIOR.json",
        f"preds_win1s_{pid}_ETRI_{kind_upper}.json",
    ]
    
    gt_path = pred_path = None
    for pat in gt_patterns:
        p = gt_dir / pat
        if p.exists():
            gt_path = p
            break
    
    for pat in pred_patterns:
        p = pred_dir / pat
        if p.exists():
            pred_path = p
            break
    
    if not gt_path or not pred_path:
        return None
    
    gt_segs = load_json(gt_path)
    pred_segs = load_json(pred_path)
    
    if debug:
        print(f"\n{'='*70}")
        print(f"[DEBUG] {pid}")
        print(f"{'='*70}")
    
    gt_labels = set(lab for lab, _, _ in gt_segs)
    pred_labels = set(lab for lab, _, _ in pred_segs)
    
    results = {}
    
    for label in ALL_LABELS:
        gt_has = label in gt_labels
        pred_has = label in pred_labels
        
        if not gt_has:
            # GT가 없으면 평가 불가
            results[label] = {"matched": 0, "total_gt": 0, "score": None}
            
        elif gt_has and not pred_has:
            # GT는 있는데 Pred가 없음
            gt_label_segs = [(t0, t1) for lab, t0, t1 in gt_segs if lab == label]
            gt_windows = generate_windows(gt_label_segs, WINDOW_SIZE, STRIDE)
            total_gt = len(gt_windows)
            
            if debug:
                print(f"\n[{label.upper()}] GT 있음, Pred 없음")
                print(f"  GT 구간: {gt_label_segs}")
                print(f"  GT 윈도우 수: {total_gt}")
            
            results[label] = {"matched": 0, "total_gt": total_gt, "score": 0.0}
            
        else:
            # GT & Pred 둘 다 존재
            gt_label_segs = [(t0, t1) for lab, t0, t1 in gt_segs if lab == label]
            pred_label_segs = [(t0, t1) for lab, t0, t1 in pred_segs if lab == label]

            gt_windows = generate_windows(gt_label_segs, WINDOW_SIZE, STRIDE)
            pred_windows = generate_windows(pred_label_segs, WINDOW_SIZE, STRIDE)
            
            if debug:
                print(f"\n[{label.upper()}] GT & Pred 둘 다 존재")
                print(f"  GT 구간: {gt_label_segs}")
                print(f"  GT 윈도우 수: {len(gt_windows)}")
                if len(gt_windows) <= 10:
                    print(f"  GT 윈도우: {gt_windows}")
                else:
                    print(f"  GT 윈도우 (처음 5개): {gt_windows[:5]}")
                
                print(f"  Pred 원본 구간 수: {len(pred_label_segs)}")
                print(f"  Pred 윈도우 수: {len(pred_windows)}")
                if len(pred_windows) <= 10:
                    print(f"  Pred 윈도우: {pred_windows}")
                else:
                    print(f"  Pred 윈도우 (처음 5개): {pred_windows[:5]}")
                print(f"\n  윈도우 매칭 (IoU threshold={TIOU_THRESHOLD}):")
            
            matched_count, unmatched_count = match_windows(gt_windows, pred_windows, TIOU_THRESHOLD, debug)
            total_gt = len(gt_windows)
            score = matched_count / total_gt if total_gt > 0 else 0.0
            
            if debug:
                print(f"\n  결과: Matched={matched_count}, Unmatched={unmatched_count}, Total GT={total_gt}")
                print(f"  Score: {score:.1%} ({matched_count}/{total_gt} GT 윈도우 일치)")
            
            results[label] = {"matched": matched_count, "total_gt": total_gt, "score": score}
    
    return results


def save_results_json(all_results: Dict, persons: List[str], kind: str, output_path: Path):
    """결과를 JSON으로 저장"""
    # Per-person 결과
    per_person = defaultdict(dict)
    for label, data_list in all_results.items():
        for i, person in enumerate(persons):
            if i < len(data_list):
                per_person[person][label] = data_list[i]
    
    # Label-wise 집계
    label_wise = {}
    for label in sorted(all_results.keys()):
        data = all_results[label]
        total_matched = sum(d["matched"] for d in data)
        total_gt = sum(d["total_gt"] for d in data)
        
        score = total_matched / total_gt if total_gt > 0 else None
        
        label_wise[label] = {
            "score": round(score, 3) if score is not None else None,
            "total_matched": total_matched,
            "total_gt": total_gt,
            "num_persons": len(data)
        }
    
    # ===== 그룹별 집계 (Macro Average) =====
    # 일상 행동 그룹 - 각 라벨의 score 평균
    daily_scores = []
    daily_matched_total = 0
    daily_gt_total = 0
    for label in DAILY_ACTIVITIES:
        if label in all_results:
            data = all_results[label]
            total_matched = sum(d["matched"] for d in data)
            total_gt = sum(d["total_gt"] for d in data)
            daily_matched_total += total_matched
            daily_gt_total += total_gt
            if total_gt > 0:
                daily_scores.append(total_matched / total_gt)
    
    daily_score = sum(daily_scores) / len(daily_scores) if daily_scores else 0.0

    # 이상 행동 그룹 - 각 라벨의 score 평균
    abnormal_scores = []
    abnormal_matched_total = 0
    abnormal_gt_total = 0
    for label in ABNORMAL_ACTIVITIES:
        if label in all_results:
            data = all_results[label]
            total_matched = sum(d["matched"] for d in data)
            total_gt = sum(d["total_gt"] for d in data)
            abnormal_matched_total += total_matched
            abnormal_gt_total += total_gt
            if total_gt > 0:
                abnormal_scores.append(total_matched / total_gt)
    
    abnormal_score = sum(abnormal_scores) / len(abnormal_scores) if abnormal_scores else 0.0
    
    # Overall 집계 (Macro Average) - 각 라벨의 score 평균
    all_label_scores = []
    total_matched_sum = 0
    total_gt_sum = 0
    for label in ALL_LABELS:
        if label in all_results:
            data = all_results[label]
            total_matched = sum(d["matched"] for d in data)
            total_gt = sum(d["total_gt"] for d in data)
            total_matched_sum += total_matched
            total_gt_sum += total_gt
            if total_gt > 0:
                all_label_scores.append(total_matched / total_gt)
    
    overall_score = sum(all_label_scores) / len(all_label_scores) if all_label_scores else 0.0
    
    overall = {
        "score": round(overall_score, 3),
        "total_matched": total_matched_sum,
        "total_gt": total_gt_sum
    }
    
    # 최종 결과
    result = {
        "metadata": {
            "evaluation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset": kind.upper(),
            "window_size": WINDOW_SIZE,
            "stride": STRIDE,
            "tiou_threshold": TIOU_THRESHOLD,
            "num_persons": len(persons),
            "score_type": "macro_average"
        },
        "per_person": dict(per_person),
        "label_wise": label_wise,
        "group_wise": {
            "daily_activities": {
                "score": round(daily_score, 3),
                "total_matched": daily_matched_total,
                "total_gt": daily_gt_total,
                "labels": sorted(list(DAILY_ACTIVITIES))
            },
            "abnormal_activities": {
                "score": round(abnormal_score, 3),
                "total_matched": abnormal_matched_total,
                "total_gt": abnormal_gt_total,
                "labels": sorted(list(ABNORMAL_ACTIVITIES))
            }
        },
        "overall": overall
    }
    
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"\n[SAVED] JSON → {output_path}")


def save_results_csv(all_results: Dict, persons: List[str], kind: str, output_path: Path):
    """결과를 CSV로 저장"""
    import csv
    
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["person", "label", "matched", "total_gt", "score"])
        
        for label in sorted(all_results.keys()):
            data_list = all_results[label]
            for i, person in enumerate(persons):
                if i < len(data_list):
                    d = data_list[i]
                    score_str = f"{d['score']:.3f}" if d['score'] is not None else "N/A"
                    
                    writer.writerow([
                        person, label, 
                        d["matched"], d["total_gt"],
                        score_str
                    ])
    
    print(f"[SAVED] CSV → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Window-based Score evaluation (Macro Average)")
    parser.add_argument("--persons", nargs="+", default=["P002"], help="Person IDs")
    parser.add_argument("--all", action="store_true", help="Evaluate all (P001~P050)")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    args = parser.parse_args()
    
    persons = PERSONS_ALL if args.all else args.persons
    all_results = defaultdict(list)
    successful_persons = []
    
    # scenario만 처리
    kind = "scenario"
    
    print(f"Evaluating {len(persons)} person(s) on SCENARIO...")
    print(f"Window-based evaluation: {WINDOW_SIZE}s window, {STRIDE}s stride")
    print(f"Score type: Macro Average (simple average of label scores)\n")
    
    for pid in persons:
        results = evaluate_one_person(pid, kind, debug=args.debug)
        if results is None:
            print(f"[SKIP] {pid} - file not found")
            continue
        
        if not args.debug:
            print(f"[OK] {pid}")
        
        successful_persons.append(pid)
        for label, metrics in results.items():
            all_results[label].append(metrics)
    
    # 콘솔 출력
    print("\n" + "="*70)
    print("LABEL-WISE RESULTS (Window-based Score)")
    print("="*70)
    
    for label in sorted(all_results.keys()):
        data = all_results[label]
        n = len(data)
        
        total_matched = sum(d["matched"] for d in data)
        total_gt = sum(d["total_gt"] for d in data)
        
        score = total_matched / total_gt if total_gt > 0 else None
        
        print(f"\n{label.upper()}: (n={n} persons)")
        if score is not None:
            print(f"  Score: {score:.3f}")
        else:
            print(f"  Score: N/A (no GT)")
        print(f"  Matched: {total_matched}")
        print(f"  Total GT: {total_gt}")
    
    # ===== 그룹별 집계 출력 (Macro Average) =====
    # 일상 행동
    daily_scores = []
    daily_matched_total = 0
    daily_gt_total = 0
    for label in DAILY_ACTIVITIES:
        if label in all_results:
            data = all_results[label]
            total_matched = sum(d["matched"] for d in data)
            total_gt = sum(d["total_gt"] for d in data)
            daily_matched_total += total_matched
            daily_gt_total += total_gt
            if total_gt > 0:
                daily_scores.append(total_matched / total_gt)
    
    daily_score = sum(daily_scores) / len(daily_scores) if daily_scores else 0.0

    # 이상 행동
    abnormal_scores = []
    abnormal_matched_total = 0
    abnormal_gt_total = 0
    for label in ABNORMAL_ACTIVITIES:
        if label in all_results:
            data = all_results[label]
            total_matched = sum(d["matched"] for d in data)
            total_gt = sum(d["total_gt"] for d in data)
            abnormal_matched_total += total_matched
            abnormal_gt_total += total_gt
            if total_gt > 0:
                abnormal_scores.append(total_matched / total_gt)
    
    abnormal_score = sum(abnormal_scores) / len(abnormal_scores) if abnormal_scores else 0.0
    
    print("\n" + "="*70)
    print("GROUP-WISE RESULTS (Macro Average)")
    print("="*70)
    
    print(f"\nDAILY ACTIVITIES:")
    print(f"  Score: {daily_score:.3f} (average of {len(daily_scores)} label scores)")
    print(f"  Matched: {daily_matched_total}")
    print(f"  Total GT: {daily_gt_total}")
    print(f"  Labels: {', '.join(sorted(DAILY_ACTIVITIES))}")
    
    print(f"\nABNORMAL ACTIVITIES:")
    print(f"  Score: {abnormal_score:.3f} (average of {len(abnormal_scores)} label scores)")
    print(f"  Matched: {abnormal_matched_total}")
    print(f"  Total GT: {abnormal_gt_total}")
    print(f"  Labels: {', '.join(sorted(ABNORMAL_ACTIVITIES))}")
    
    # 전체 평균 (Macro Average)
    all_label_scores = []
    total_matched_sum = 0
    total_gt_sum = 0
    for label in ALL_LABELS:
        if label in all_results:
            data = all_results[label]
            total_matched = sum(d["matched"] for d in data)
            total_gt = sum(d["total_gt"] for d in data)
            total_matched_sum += total_matched
            total_gt_sum += total_gt
            if total_gt > 0:
                all_label_scores.append(total_matched / total_gt)
    
    overall_score = sum(all_label_scores) / len(all_label_scores) if all_label_scores else 0.0
    
    print("\n" + "="*70)
    print("OVERALL (MACRO AVERAGE)")
    print("="*70)
    print(f"Score: {overall_score:.3f} (average of {len(all_label_scores)} label scores)")
    print(f"Matched: {total_matched_sum}")
    print(f"Total GT: {total_gt_sum}")
    
    # 파일 저장 (timestamp 포함)
    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"score_{kind}_{timestamp}.json"
    csv_path = output_dir / f"score_{kind}_{timestamp}.csv"
    
    save_results_json(all_results, successful_persons, kind, json_path)
    save_results_csv(all_results, successful_persons, kind, csv_path)
    
    print(f"\n{'='*70}")
    print(f"[DONE] Evaluation complete! Results saved to:")
    print(f"  JSON: {json_path.name}")
    print(f"  CSV:  {csv_path.name}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()