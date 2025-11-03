#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit Action Recognition App
- 실시간 비디오 처리 및 예측 표시
- action_recognition.py와 pred4.py 로직 정확히 재사용
"""

import streamlit as st
import cv2
import numpy as np
import torch
import json
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Dict, Tuple
import tempfile

# ===== Import from existing files (DO NOT MODIFY LOGIC) =====
from action_recognition import (
    YOLO,
    GTLabelLoader,
    RealtimeOverlay,
    TorchVisionVideoClassifier,
    HuggingFaceVideoClassifier,
    detect_context_objects,
    detect_falling,
    detect_static_after_falling,
    merge_track_predictions,
    crop_and_pad,
    LABEL_MAPPING,
)

from action_recognition_pred4 import (
    apply_corrections,
    create_1s_windows,
    ZS_LABELS,
)

from eval_label_window_score import (
    load_json,
    generate_windows,
    match_windows,
    evaluate_one_person,  # 이미 저장된 파일 기반 평가
    ALL_LABELS,
    DAILY_ACTIVITIES,
    ABNORMAL_ACTIVITIES,
    WINDOW_SIZE,
    STRIDE,
    TIOU_THRESHOLD,
    ROOT,  # data_raw/eldery_activity 경로
)

from ultralytics.utils.torch_utils import select_device


# ===== Configuration =====
DEFAULT_WEIGHTS = "yolo11x.pt"
DEFAULT_VIDEO_CLASSIFIER = "microsoft/xclip-base-patch16-zero-shot"
DEFAULT_NUM_SAMPLES = 32
DEFAULT_SKIP_FRAME = 1
DEFAULT_OVERLAP = 0.5
MIN_SEG_DUR = 0.5


# ===== Utility Functions =====
def find_gt_file(video_filename: str, gt_root: Path) -> Path:
    """
    비디오 파일명에서 GT JSON 파일 찾기
    예: P002_ETRI_SCENARIO_PLUS_SENIOR.mp4
    → ../../../data_raw/eldery_activity/ann/P002_ETRI_SCENARIO_PLUS_SENIOR.json
    """
    stem = Path(video_filename).stem
    
    # Try exact match first
    gt_path = gt_root / f"{stem}.json"
    if gt_path.exists():
        return gt_path
    
    # Try without extension variations
    for pattern in [f"{stem}.json", f"{stem}_PLUS_SENIOR.json"]:
        gt_path = gt_root / pattern
        if gt_path.exists():
            return gt_path
    
    return None


def save_uploaded_file(uploaded_file) -> Path:
    """업로드된 파일을 임시 디렉토리에 저장"""
    temp_dir = Path(tempfile.gettempdir()) / "streamlit_videos"
    temp_dir.mkdir(exist_ok=True)
    
    temp_path = temp_dir / uploaded_file.name
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return temp_path


def get_video_info(video_path: Path) -> Tuple[float, float, int]:
    """비디오 정보 가져오기"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0, 30.0, 0
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if frame_count > 0 else 0.0
    
    cap.release()
    return duration, fps, frame_count


def extract_pid_and_kind(video_filename: str) -> Tuple[str, str]:
    """
    비디오 파일명에서 PID와 KIND 추출
    예: P002_ETRI_SCENARIO_PLUS_SENIOR.mp4 → ("P002", "SCENARIO")
    """
    stem = Path(video_filename).stem
    parts = stem.split('_')
    
    if len(parts) >= 3:
        pid = parts[0]  # P002
        kind = parts[2]  # SCENARIO or MIXED
        return pid, kind
    
    return None, None


def check_pred_json_exists(pid: str, kind: str) -> Path:
    """
    이미 저장된 pred JSON 파일이 있는지 확인
    /pred/scenario/ann/preds_win1s_P002_ETRI_SCENARIO_PLUS_SENIOR.json
    """
    kind_lower = kind.lower()
    pred_dir = ROOT / "pred" / kind_lower / "ann"
    
    patterns = [
        f"preds_win1s_{pid}_ETRI_{kind.upper()}_PLUS_SENIOR.json",
        f"preds_win1s_{pid}_ETRI_{kind.upper()}.json",
    ]
    
    for pattern in patterns:
        pred_path = pred_dir / pattern
        if pred_path.exists():
            return pred_path
    
    return None


# ===== Model Caching =====
@st.cache_resource
def load_models(weights: str, video_classifier_model: str, device: str, fp16: bool):
    """
    모델을 한 번만 로드하고 캐시에 저장
    설정이 바뀌면 자동으로 다시 로드됨
    """
    device_obj = select_device(device)
    
    # YOLO 로드
    yolo_model = YOLO(weights).to(device_obj)
    
    # Video Classifier 로드
    if video_classifier_model in TorchVisionVideoClassifier.available_model_names():
        video_classifier = TorchVisionVideoClassifier(
            video_classifier_model, device=device_obj
        )
    else:
        video_classifier = HuggingFaceVideoClassifier(
            ZS_LABELS, 
            model_name=video_classifier_model, 
            device=device_obj, 
            fp16=fp16
        )
    
    return yolo_model, video_classifier


# ===== StreamlitProcessor Class =====
class StreamlitProcessor:
    """
    action_recognition.py의 run() 함수 로직을 정확히 복사
    단, 파일 저장 제거하고 프레임을 yield
    """
    
    def __init__(
        self,
        video_path: Path,
        gt_path: Path,
        yolo_model,  # 캐시된 모델 받기
        video_classifier,  # 캐시된 모델 받기
        device: str,
        num_samples: int,
        skip_frame: int,
        overlap: float,
    ):
        self.video_path = video_path
        self.device = select_device(device)
        
        # Use cached models
        self.yolo_model = yolo_model
        self.video_classifier = video_classifier
        
        # GT Loader & Overlay
        self.gt_loader = GTLabelLoader(str(gt_path)) if gt_path else GTLabelLoader(None)
        self.overlay = RealtimeOverlay(has_gt=bool(gt_path))
        
        # Video capture
        self.cap = cv2.VideoCapture(str(video_path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        
        # Parameters
        self.num_samples = num_samples
        self.skip_frame = skip_frame
        self.overlap = overlap
        self.seq_len_frames = max(1, num_samples * max(1, skip_frame))
        self.stride_frames = max(1, int(self.seq_len_frames * (1.0 - overlap)))
        
        # Track storage (EXACTLY as in action_recognition.py)
        self.pred_runs_by_track = defaultdict(list)
        self.last_pred = {}
        self.track_history = defaultdict(list)
        self.bbox_history = defaultdict(list)
        self.final_label_by_tid = {}
        
        # Statistics
        self.constraint_stats = {
            'fighting_global': 0,
            'eating_to_med': 0,
            'med_to_eating': 0,
            'eating_to_other': 0,
            'med_to_other': 0,
            'resting_to_med': 0,
            'resting_to_eating': 0,
            'sleeping_standing_skipped': 0,
            'sleeping_lying_confirmed': 0,
            'total_background': 0
        }
    
    def process_video(self):
        """
        Generator: 프레임별로 처리하고 yield
        ===== action_recognition.py의 run() 함수 로직 정확히 복사 =====
        """
        frame_counter = 0
        crops_to_infer, track_ids_to_infer, boxes_to_infer = [], [], []
        
        while self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                break
            
            frame_counter += 1
            
            # ===== Tracking (EXACT COPY) =====
            results = self.yolo_model.track(
                frame, 
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0], 
                conf=0.1, 
                verbose=False
            )
            
            from ultralytics.utils.plotting import Annotator
            annotator = Annotator(frame, line_width=3, font_size=4, pil=False)
            boxes_obj = results[0].boxes
            
            if getattr(boxes_obj, "is_track", False) and (boxes_obj.id is not None):
                boxes = boxes_obj.xyxy.cpu().numpy()
                track_ids = boxes_obj.id.cpu().numpy()
                num_tracks_in_frame = len(track_ids)
                
                if frame_counter % self.skip_frame == 0:
                    crops_to_infer, track_ids_to_infer, boxes_to_infer = [], [], []
                
                for box, track_id in zip(boxes, track_ids):
                    if frame_counter % self.skip_frame == 0:
                        crop = crop_and_pad(frame, box, 10)
                        self.track_history[track_id].append(crop)
                    if len(self.track_history[track_id]) > self.num_samples:
                        self.track_history[track_id].pop(0)
                    if len(self.track_history[track_id]) == self.num_samples and frame_counter % self.skip_frame == 0:
                        crops = self.video_classifier.preprocess_crops_for_video_cls(
                            self.track_history[track_id]
                        )
                        crops_to_infer.append(crops)
                        track_ids_to_infer.append(int(track_id))
                        boxes_to_infer.append(box)
                
                # ===== Inference (EXACT COPY) =====
                if (frame_counter % self.skip_frame == 0) and \
                   (frame_counter % self.stride_frames == 0) and crops_to_infer:
                    
                    crops_batch = torch.cat(crops_to_infer, dim=0)
                    outputs = self.video_classifier(crops_batch)
                    pred_labels, pred_confs, original_labels = self.video_classifier.postprocess(outputs)
                    
                    center = (frame_counter - self.seq_len_frames / 2) / self.fps
                    half = (self.seq_len_frames / 2) / self.fps
                    t0, t1 = max(0.0, center - half), center + half
                    
                    # Current labels collection
                    current_labels = []
                    for labs in pred_labels:
                        if isinstance(labs, str):
                            current_labels.append(labs)
                        else:
                            current_labels.append(labs[0])
                    
                    # Fighting detection
                    has_fighting_global = 'fighting' in current_labels
                    
                    # BBox history update
                    for tid, box in zip(track_ids_to_infer, boxes_to_infer):
                        current_time = frame_counter / self.fps
                        self.bbox_history[tid].append((current_time, box))
                        self.bbox_history[tid] = [
                            (t, b) for t, b in self.bbox_history[tid]
                            if current_time - t <= 2.0
                        ]
                    
                    # ===== Constraint Application (EXACT COPY) =====
                    for tid, labs, confs, origs, box in zip(
                        track_ids_to_infer, pred_labels, pred_confs, original_labels, boxes_to_infer
                    ):
                        if isinstance(labs, str):
                            labs, confs = [labs], [confs]
                        
                        original_label = labs[0]
                        final_label = None
                        
                        # Falling detection
                        is_falling_detected = detect_falling(self.bbox_history[tid], self.fps)
                        if is_falling_detected:
                            final_label = 'falling'
                            if original_label != 'falling':
                                self.constraint_stats['falling_bbox_detected'] = \
                                    self.constraint_stats.get('falling_bbox_detected', 0) + 1
                        
                        # Falling to Sleeping
                        if final_label == 'falling':
                            is_static = detect_static_after_falling(self.bbox_history[tid], self.fps)
                            if is_static:
                                final_label = 'sleeping'
                                self.constraint_stats['falling_to_sleeping'] = \
                                    self.constraint_stats.get('falling_to_sleeping', 0) + 1
                        
                        # Fighting constraint
                        if final_label is None and has_fighting_global and num_tracks_in_frame >= 2:
                            final_label = 'fighting'
                            if original_label != 'fighting':
                                self.constraint_stats['fighting_global'] += 1
                        
                        # Top-k iteration with all constraints
                        else:
                            has_med_obj, has_eat_obj = detect_context_objects(
                                frame, box, self.yolo_model, self.device
                            )
                            bbox_ratio = (box[2] - box[0]) / (box[3] - box[1]) \
                                if (box[3] - box[1]) > 0 else 0.0
                            
                            for candidate in labs:
                                # Sleeping
                                if candidate == 'sleeping':
                                    if bbox_ratio > 1.2:
                                        final_label = 'sleeping'
                                        self.constraint_stats['sleeping_lying_confirmed'] += 1
                                        break
                                    elif bbox_ratio < (1.0 / 1.6):
                                        self.constraint_stats['sleeping_standing_skipped'] += 1
                                        continue
                                    else:
                                        final_label = 'sleeping'
                                        break
                                
                                # Eating
                                elif candidate == 'eating':
                                    if has_eat_obj:
                                        final_label = 'eating'
                                        break
                                    elif has_med_obj and 'medication' in labs[:3]:
                                        final_label = 'medication'
                                        if original_label == 'eating':
                                            self.constraint_stats['eating_to_med'] += 1
                                        break
                                    else:
                                        if original_label == 'eating':
                                            self.constraint_stats['eating_to_other'] += 1
                                        continue
                                
                                # Medication
                                elif candidate == 'medication':
                                    if has_med_obj:
                                        final_label = 'medication'
                                        break
                                    elif has_eat_obj and 'eating' in labs[:3]:
                                        final_label = 'eating'
                                        if original_label == 'medication':
                                            self.constraint_stats['med_to_eating'] += 1
                                        break
                                    else:
                                        if original_label == 'medication':
                                            self.constraint_stats['med_to_other'] += 1
                                        continue
                                
                                # Resting
                                elif candidate == 'resting':
                                    if has_med_obj and 'medication' in labs:
                                        final_label = 'medication'
                                        if original_label == 'resting':
                                            self.constraint_stats['resting_to_med'] += 1
                                        break
                                    elif has_eat_obj and 'eating' in labs:
                                        final_label = 'eating'
                                        if original_label == 'resting':
                                            self.constraint_stats['resting_to_eating'] += 1
                                        break
                                    else:
                                        final_label = 'resting'
                                        break
                                
                                # Fighting
                                elif candidate == 'fighting':
                                    continue
                                
                                # Other labels
                                else:
                                    final_label = candidate
                                    break
                        
                        # Background fallback
                        if final_label is None:
                            final_label = 'background'
                            self.constraint_stats['total_background'] += 1
                        
                        # Store final label
                        self.final_label_by_tid[int(tid)] = final_label
                        
                        # Save to track predictions
                        self.pred_runs_by_track[tid].append({
                            "t0": t0,
                            "t1": t1,
                            "label": final_label,
                            "score": float(confs[0]),
                            "bbox": box.tolist(),
                            "top_k_labels": labs,
                            "top_k_scores": confs,
                            "num_tracks": num_tracks_in_frame
                        })
                        self.last_pred[int(tid)] = (labs, confs, origs)
                
                # ===== Overlay (EXACT COPY) =====
                for i, (box, tid) in enumerate(zip(boxes, track_ids)):
                    tid = int(tid)
                    display = self.final_label_by_tid.get(tid, "")
                    annotator.box_label(box, display, color=(0, 0, 255))
            
            frame = annotator.result()
            
            # ===== GT vs Pred (EXACT COPY) =====
            current_time = frame_counter / self.fps
            gt_now = self.gt_loader.get_label_at_time(current_time) \
                if self.gt_loader.annotations else None
            
            active_tids = set()
            if getattr(boxes_obj, "is_track", False) and (boxes_obj.id is not None):
                active_tids = {int(t) for t in boxes_obj.id.cpu().numpy().tolist()}
            
            for tid in list(self.final_label_by_tid.keys()):
                if tid not in active_tids:
                    del self.final_label_by_tid[tid]
            
            active_labels = [
                self.final_label_by_tid[tid] 
                for tid in active_tids 
                if tid in self.final_label_by_tid
            ]
            pred_now = Counter(active_labels).most_common(1)[0][0] \
                if active_labels else None
            
            frame = self.overlay.render_top_info(frame, current_time, gt_now, pred_now)
            
            # ===== YIELD instead of out.write() =====
            progress = frame_counter / self.total_frames if self.total_frames > 0 else 0.0
            
            # Convert BGR to RGB for Streamlit
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            yield {
                'frame': frame_rgb,
                'time': current_time,
                'gt_label': gt_now,
                'pred_label': pred_now,
                'progress': progress,
                'frame_counter': frame_counter
            }
        
        self.cap.release()
    
    def get_raw_annotations(self) -> List[Dict]:
        """누적된 예측 데이터를 annotations로 변환"""
        return merge_track_predictions(self.pred_runs_by_track, min_dur=MIN_SEG_DUR)
    
    def get_stats(self) -> Dict:
        """통계 반환"""
        return self.constraint_stats


# ===== Streamlit UI =====
def main():
    st.set_page_config(
        page_title="Action Recognition Demo",
        page_icon="🎬",
        layout="wide"
    )
    
    st.title("🎬 실시간 행동 인식 시스템")
    st.markdown("---")
    
    # Sidebar: Configuration
    with st.sidebar:
        st.header("⚙️ 설정")
        
        gt_root = st.text_input(
            "GT 파일 경로",
            value="../../../data_raw/eldery_activity/ann",
            help="Ground Truth JSON 파일이 있는 디렉토리"
        )
        
        st.markdown("---")
        st.subheader("모델 설정")
        
        weights = st.selectbox(
            "YOLO 모델",
            ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt"],
            index=4
        )
        
        video_classifier = st.selectbox(
            "Video Classifier",
            ["microsoft/xclip-base-patch16-zero-shot", "microsoft/xclip-base-patch32"],
            index=0
        )
        
        device = st.selectbox("Device", ["", "cpu", "cuda:0"], index=0)
        
        st.markdown("---")
        st.subheader("처리 설정")
        
        num_samples = st.slider("Video Sequence Samples", 8, 64, 32)
        skip_frame = st.slider("Skip Frame", 1, 4, 1)
        overlap = st.slider("Overlap Ratio", 0.0, 0.75, 0.5)
        fp16 = st.checkbox("FP16", value=False)
    
    # Main area: File upload
    uploaded_file = st.file_uploader(
        "비디오 파일 업로드 (.mp4)",
        type=['mp4', 'avi', 'mov']
    )
    
    if uploaded_file is not None:
        # Save uploaded file
        with st.spinner("파일 저장 중..."):
            video_path = save_uploaded_file(uploaded_file)
        
        st.success(f"✅ 업로드 완료: {uploaded_file.name}")
        
        # Find GT file
        gt_root_path = Path(gt_root)
        gt_path = find_gt_file(uploaded_file.name, gt_root_path)
        
        if gt_path:
            st.info(f"📄 GT 파일 발견: {gt_path.name}")
        else:
            st.warning("⚠️ GT 파일을 찾을 수 없습니다. 예측만 수행됩니다.")
        
        # Video info
        duration, fps, frame_count = get_video_info(video_path)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Duration", f"{duration:.1f}s")
        col2.metric("FPS", f"{fps:.1f}")
        col3.metric("Frames", frame_count)
        
        st.markdown("---")
        
        # Load models BEFORE button (cached)
        with st.spinner("🔄 모델 로딩 중... (첫 실행만 시간 소요)"):
            yolo_model, video_classifier = load_models(
                weights=weights,
                video_classifier_model=video_classifier,
                device=device,
                fp16=fp16
            )
        
        st.success("✅ 모델 준비 완료!")
        
        # Start button
        if st.button("🚀 예측 시작", type="primary"):
            # Initialize processor with cached models
            processor = StreamlitProcessor(
                video_path=video_path,
                gt_path=gt_path,
                yolo_model=yolo_model,
                video_classifier=video_classifier,
                device=device,
                num_samples=num_samples,
                skip_frame=skip_frame,
                overlap=overlap,
            )
            
            st.markdown("---")
            
            # ===== Pass 1: Real-time Processing =====
            st.subheader("🎬 실시간 예측")
            
            # Create placeholders
            frame_placeholder = st.empty()
            progress_bar = st.progress(0)
            
            info_col1, info_col2, info_col3 = st.columns(3)
            time_metric = info_col1.empty()
            gt_metric = info_col2.empty()
            pred_metric = info_col3.empty()
            
            # Process video
            for data in processor.process_video():
                frame_placeholder.image(
                    data['frame'],
                    channels="RGB",
                    width='stretch'
                )
                
                progress_bar.progress(data['progress'])
                
                time_metric.metric("⏱️ Time", f"{data['time']:.1f}s")
                
                if data['gt_label']:
                    gt_metric.metric("✅ Ground Truth", data['gt_label'])
                
                if data['pred_label']:
                    match = data['gt_label'] == data['pred_label'] if data['gt_label'] else None
                    pred_metric.metric(
                        "🔮 Prediction",
                        data['pred_label'],
                        delta="Match!" if match else None,
                        delta_color="normal" if match else "off"
                    )
            
            st.success("✅ 예측 완료!")
            
            # ===== Evaluation using pre-saved JSON =====
            st.markdown("---")
            st.subheader("📊 평가 결과")
            
            # Extract PID and KIND from filename
            pid, kind = extract_pid_and_kind(uploaded_file.name)
            
            if not pid or not kind:
                st.error("❌ 파일명에서 PID를 추출할 수 없습니다.")
                st.info(f"파일명 형식: P002_ETRI_SCENARIO_PLUS_SENIOR.mp4")
            else:
                # Check if pred JSON exists
                pred_json_path = check_pred_json_exists(pid, kind)
                
                if not pred_json_path:
                    st.warning(f"⚠️ 예측 결과 JSON 파일을 찾을 수 없습니다.")
                    st.info(f"경로: {ROOT}/pred/{kind.lower()}/ann/preds_win1s_{pid}_*.json")
                    st.info("먼저 pred4.py를 실행하여 예측 결과를 저장해주세요.")
                else:
                    # Evaluate using saved JSON
                    with st.spinner("평가 계산 중..."):
                        results = evaluate_one_person(pid, kind, debug=False)
                    
                    if results is None:
                        st.error("❌ 평가 실패: GT 파일을 찾을 수 없습니다.")
                    else:
                        # Calculate aggregated scores
                        label_wise = {}
                        for label in ALL_LABELS:
                            if label in results:
                                data = results[label]
                                total_matched = data["matched"]
                                total_gt = data["total_gt"]
                                score = total_matched / total_gt if total_gt > 0 else None
                                label_wise[label] = {
                                    "score": score,
                                    "matched": total_matched,
                                    "total_gt": total_gt
                                }
                        
                        # Group-wise (Macro Average)
                        daily_scores = []
                        for label in DAILY_ACTIVITIES:
                            if label in label_wise and label_wise[label]['score'] is not None:
                                daily_scores.append(label_wise[label]['score'])
                        
                        abnormal_scores = []
                        for label in ABNORMAL_ACTIVITIES:
                            if label in label_wise and label_wise[label]['score'] is not None:
                                abnormal_scores.append(label_wise[label]['score'])
                        
                        all_scores = []
                        for label in ALL_LABELS:
                            if label in label_wise and label_wise[label]['score'] is not None:
                                all_scores.append(label_wise[label]['score'])
                        
                        group_wise = {
                            'daily_activities': {
                                'score': sum(daily_scores) / len(daily_scores) if daily_scores else 0.0,
                                'labels': sorted(list(DAILY_ACTIVITIES))
                            },
                            'abnormal_activities': {
                                'score': sum(abnormal_scores) / len(abnormal_scores) if abnormal_scores else 0.0,
                                'labels': sorted(list(ABNORMAL_ACTIVITIES))
                            }
                        }
                        
                        overall_score = sum(all_scores) / len(all_scores) if all_scores else 0.0
                        
                        evaluation_results = {
                            'label_wise': label_wise,
                            'group_wise': group_wise,
                            'overall': overall_score
                        }
                        evaluation_results = {
                            'label_wise': label_wise,
                            'group_wise': group_wise,
                            'overall': overall_score
                        }
                        
                        st.success("✅ 평가 완료!")
                        st.markdown("---")
                        
                        # ===== Display Results =====
                        st.subheader("📈 평가 결과")
                        
                        # Overall Score
                        st.metric(
                            "🎯 전체 점수 (Overall)",
                            f"{evaluation_results['overall']:.3f}",
                            help="Macro Average: 모든 라벨의 평균"
                        )
                        
                        st.markdown("---")
                        
                        # Group-wise Scores
                        st.subheader("그룹별 점수")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.metric(
                                "🏃 일상 행동",
                                f"{evaluation_results['group_wise']['daily_activities']['score']:.3f}",
                                help=f"Labels: {', '.join(evaluation_results['group_wise']['daily_activities']['labels'])}"
                            )
                        
                        with col2:
                            st.metric(
                                "⚠️ 이상 행동",
                                f"{evaluation_results['group_wise']['abnormal_activities']['score']:.3f}",
                                help=f"Labels: {', '.join(evaluation_results['group_wise']['abnormal_activities']['labels'])}"
                            )
                        
                        st.markdown("---")
                        
                        # Label-wise Scores
                        st.subheader("라벨별 점수")
                        
                        # Prepare data for chart
                        label_scores = {}
                        for label, metrics in evaluation_results['label_wise'].items():
                            if metrics['score'] is not None:
                                label_scores[label] = metrics['score']
                        
                        if label_scores:
                            # Bar chart
                            st.bar_chart(label_scores)
                            
                            # Detailed table
                            st.markdown("#### 상세 결과")
                            
                            table_data = []
                            for label in sorted(label_scores.keys()):
                                metrics = evaluation_results['label_wise'][label]
                                table_data.append({
                                    "Label": label,
                                    "Score": f"{metrics['score']:.3f}",
                                    "Matched": metrics['matched'],
                                    "Total GT": metrics['total_gt'],
                                    "Accuracy": f"{metrics['score']*100:.1f}%"
                                })
                            
                            st.dataframe(table_data, width='stretch')
            
            # Cleanup
            try:
                video_path.unlink()
            except:
                pass


if __name__ == "__main__":
    main()