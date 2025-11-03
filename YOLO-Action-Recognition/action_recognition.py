# action_recognition.py
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
# constraint를 준 버전

from __future__ import annotations

import argparse
from collections import defaultdict, Counter
from urllib.parse import urlparse

import cv2
import numpy as np
import torch
from transformers import AutoModel, AutoProcessor
import json
from pathlib import Path

from ultralytics import YOLO
from ultralytics.data.loaders import get_best_youtube_url
from ultralytics.utils.plotting import Annotator
from ultralytics.utils.torch_utils import select_device

LABEL_MAPPING = {
    # 보행
    "walking indoors": "walking",
    
    # 복약
    "holding pill bottle": "medication",
    "holding medicine container": "medication",
    "taking pills": "medication",
    "pills in hand": "medication",
    "drinking with pills": "medication",
    # "swallowing medication": "medication",
    
    # 수면
    "sleeping": "sleeping",
    "motionless lying": "sleeping",
    
    # 먹기
    "eating": "eating",
    "eating with utensils": "eating",
    "chewing food": "eating",
    "eating meal": "eating",
    
    # 운동
    "exercising": "exercising",
    "freehand calisthenics": "exercising",
    # "doing freehand exercise": "exercising",
    "massaging own shoulder": "exercising",  
    # "head rolling": "exercising",
    
    # 휴식
    "reading book": "resting",
    "reading newspaper": "resting",
    "holding remote": "resting",
    "using remote control": "resting",
    # "sitting idle": "resting",
    
    # 낙상
    "falling": "falling",
    "collapsing": "falling",
    "trip and fall": "falling",
    # "fainting collapse": "falling",
    "falling to floor": "falling",
    # "falling off bed": "falling",
    
    # 폭력
    "pushing": "fighting",              
    "grabbing": "fighting",            
    "shoving": "fighting",              
    "punching person": "fighting",    
    # "hitting": "fighting",             
    "slapping": "fighting",                      
    # "aggressive contact": "fighting",   
    # "aggressive hand motion": "fighting",
    "aggressive gesture": "fighting",

}


class GTLabelLoader:
    """GT 라벨을 타임라인별로 로드"""
    
    def __init__(self, gt_json_path: str | None):
        self.annotations = []
        if gt_json_path and Path(gt_json_path).exists():
            self.annotations = self._load_gt(gt_json_path)
    
    def _load_gt(self, json_path: str):
        """ActivityNet JSON에서 GT 로드"""
        with open(json_path, 'r', encoding='utf-8') as f:
            db = json.load(f)['database']
        vid = next(iter(db.keys()))
        
        # label을 8가지 행동으로 매핑
        anns = []
        for ann in db[vid]['annotations']:
            raw_label = ann['label'].strip()
            # A001, A003 같은 코드면 매핑 (pred4.py의 ACTION_TO_LABEL 참고)
            if raw_label.startswith('A'):
                # 간단한 매핑 (실제로는 pred4.py의 ACTION_TO_LABEL 사용)
                label_map = {
                    'A001': 'eating', 'A003': 'medication',
                    'A031': 'resting', 'A032': 'resting', 'A033': 'resting',
                    'A041': 'exercising', 'A042': 'exercising', 'A043': 'exercising',
                    'A048': 'fighting', 'A053': 'falling',
                    'A056': 'walking', 'A057': 'sleeping'
                }
                mapped = label_map.get(raw_label, raw_label.lower())
            else:
                mapped = raw_label.lower()
            
            anns.append({
                'segment': ann['segment'],
                'label': mapped
            })
        return anns
    
    def get_label_at_time(self, timestamp: float) -> str:
        """특정 시간의 GT 라벨 반환"""
        for ann in self.annotations:
            if ann['segment'][0] <= timestamp < ann['segment'][1]:
                return ann['label']
        return 'background'


class RealtimeOverlay:
    """실시간 화면 오버레이"""
    
    def __init__(self, has_gt: bool = False):
        self.has_gt = has_gt
    
    def render_top_info(self, frame, current_time: float, 
                        gt_label: str = None, pred_label: str = None):
        """우측 상단에 GT vs Pred 표시"""
        h, w = frame.shape[:2]
        
        # 반투명 배경 (크기 증가)
        overlay = frame.copy()
        cv2.rectangle(overlay, (w-500, 10), (w-10, 150), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # 시간 표시 (폰트 크기 1.2)
        time_text = f"Time: {current_time:.1f}s"
        cv2.putText(frame, time_text, (w-480, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        
        if self.has_gt and gt_label:
            # GT 라벨 (폰트 크기 1.2)
            gt_text = f"GT: {gt_label}"
            cv2.putText(frame, gt_text, (w-480, 95),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        if pred_label:
            # Pred 라벨 (폰트 크기 1.2)
            pred_text = f"Pred: {pred_label}"
            color = (0, 255, 0) if pred_label == gt_label else (0, 165, 255)
            cv2.putText(frame, pred_text, (w-480, 135),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        return frame




def merge_track_predictions(pred_runs_by_track, min_dur=0.5):
    """
    Track별 예측을 시간순으로 병합
    연속된 같은 라벨을 하나로 합침
    
    Returns:
        List[Dict]: track별로 병합된 annotations
    """
    annotations = []
    
    for track_id, preds in pred_runs_by_track.items():
        if not preds:
            continue
        
        # 시간순 정렬
        preds.sort(key=lambda x: x['t0'])
        
        # 연속 병합
        current = None
        
        for pred in preds:
            if current is None:
                # 새 segment 시작
                current = {
                    "track_id": int(track_id),
                    "segment": [pred['t0'], pred['t1']],
                    "label": pred['label'],
                    "score": pred['score'],
                    "bboxes": [pred['bbox']],
                    "top_k_labels": pred['top_k_labels'],
                    "top_k_scores": pred['top_k_scores'],
                    "frame_track_counts": [pred['num_tracks']]
                }
                continue
            
            # 같은 라벨이고 시간이 연속이면 병합
            if (pred['label'] == current['label'] and 
                pred['t0'] - current['segment'][1] < 0.6):  # 0.5초 stride + 여유
                current['segment'][1] = pred['t1']
                current['score'] = max(current['score'], pred['score'])
                current['bboxes'].append(pred['bbox'])
                current['frame_track_counts'].append(pred['num_tracks'])
            else:
                # 이전 segment 저장
                if current['segment'][1] - current['segment'][0] >= min_dur:
                    annotations.append(current)
                
                # 새 segment 시작
                current = {
                    "track_id": int(track_id),
                    "segment": [pred['t0'], pred['t1']],
                    "label": pred['label'],
                    "score": pred['score'],
                    "bboxes": [pred['bbox']],
                    "top_k_labels": pred['top_k_labels'],
                    "top_k_scores": pred['top_k_scores'],
                    "frame_track_counts": [pred['num_tracks']]
                }
        
        # 마지막 segment 저장
        if current and current['segment'][1] - current['segment'][0] >= min_dur:
            annotations.append(current)
    
    return annotations


def save_activitynet_json(annotations, video_id, out_path, fps):
    """Track별 annotations를 ActivityNet JSON 형식으로 저장"""
    db = {
        "database": {
            video_id: {
                "subset": "inference",
                "fps": fps,
                "annotations": annotations
            }
        }
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)


def detect_context_objects(frame, person_box, yolo_model, device):
    """
    프레임 전체에서 context object 감지 (사람 근처 조건 완화)
    
    Returns:
        has_medication_objects: bool (bottle or cup)
        has_eating_objects: bool (fork, spoon, bowl, apple, orange, etc)
    """
    # COCO class IDs
    MEDICATION_OBJECTS = [39, 41]  # bottle, cup
    EATING_OBJECTS = [
        42, 44, 45,  # fork, spoon, bowl
        46, 47, 49  # banana, apple, orange
    ]
    ALL_CONTEXT_OBJECTS = MEDICATION_OBJECTS + EATING_OBJECTS
    
    x1, y1, x2, y2 = person_box
    person_center_x = (x1 + x2) / 2
    person_center_y = (y1 + y2) / 2
    person_width = x2 - x1
    person_height = y2 - y1
    frame_width = frame.shape[1]
    frame_height = frame.shape[0]
    
    # 관련 객체만 detection
    results = yolo_model(frame, classes=ALL_CONTEXT_OBJECTS, conf=0.1, verbose=False)
    boxes_obj = results[0].boxes
    
    if boxes_obj is None or len(boxes_obj) == 0:
        return False, False
    
    boxes = boxes_obj.xyxy.cpu().numpy()
    classes = boxes_obj.cls.cpu().numpy().astype(int)
    
    has_medication = False
    has_eating = False
    
    # 프레임 내 object 체크 (거리 조건 완화)
    for box, cls_id in zip(boxes, classes):
        obj_x1, obj_y1, obj_x2, obj_y2 = box
        obj_center_x = (obj_x1 + obj_x2) / 2
        obj_center_y = (obj_y1 + obj_y2) / 2
        
        # 사람 bbox를 1.5배 확장
        person_w = x2 - x1
        person_h = y2 - y1
        expand_w = person_w * 0.5
        expand_h = person_h * 0.5
        expanded_x1 = x1 - expand_w
        expanded_y1 = y1 - expand_h
        expanded_x2 = x2 + expand_w
        expanded_y2 = y2 + expand_h
        
        # 물체 bbox가 확장된 사람 bbox와 겹치는지 체크
        if not (obj_x2 < expanded_x1 or obj_x1 > expanded_x2 or 
                obj_y2 < expanded_y1 or obj_y1 > expanded_y2):
            if cls_id in MEDICATION_OBJECTS:
                has_medication = True
            if cls_id in EATING_OBJECTS:
                has_eating = True
    
    return has_medication, has_eating


# def apply_context_constraint(top_k_labels, top_k_scores, has_medication_obj, has_eating_obj):
#     """
#     Object detection 결과로 라벨 보정 (모든 top-k 검증)
    
#     Rules:
#         1. eating 예측:
#            - medication 객체 있음 → medication
#            - eating 객체 있음 → eating 유지
#            - 둘 다 없음 → 다음 top-k
        
#         2. medication 예측:
#            - medication 객체 있음 → medication 유지
#            - eating 객체 있음 → eating
#            - 둘 다 없음 → 다음 top-k
        
#         3. 다음 라벨도 계속 검증 (모든 top-k 순회)
#     """
    
#     for label in top_k_labels:
#         # Case 1: eating
#         if label == 'eating':
#             # medication 객체 있고 medication이 top-3 안에 있으면 medication
#             if has_medication_obj and 'medication' in top_k_labels[:3]:
#                 return 'medication'
#             # eating 객체 있으면 eating 유지
#             if has_eating_obj:
#                 return 'eating'
#             # 둘 다 없으면 다음 라벨로 (continue)
#             continue
        
#         # Case 2: medication
#         elif label == 'medication':
#             # medication 객체 있으면 medication 유지
#             if has_medication_obj:
#                 return 'medication'
#             # eating 객체 있고 eating이 top-3 안에 있으면 eating
#             if has_eating_obj and 'eating' in top_k_labels[:3]:
#                 return 'eating'
#             # 둘 다 없으면 다음 라벨로 (continue)
#             continue
        
#         # Case 3: resting
#         elif label == 'resting':
#             # medication 객체 있으면 medication
#             if has_medication_obj and 'medication' in top_k_labels:
#                 return 'medication'
#             # eating 객체 있으면 eating
#             if has_eating_obj and 'eating' in top_k_labels:
#                 return 'eating'
#             # 둘 다 없으면 resting 유지
#             return 'resting'
        
#         # 다른 라벨은 그대로 반환
#         else:
#             return label
    
#     # 모든 top-k를 통과하지 못하면 background
#     return 'background' 

# def apply_context_constraint(top_k_labels, top_k_scores, has_medication_obj, has_eating_obj):
#     """
#     Object detection 결과로 라벨 보정
    
#     Rules:
#         1. eating 예측:
#            - eating 물체 있음 → eating 유지
#            - eating 물체 없음 & medication 물체 있음 → medication
#            - 둘 다 있음 → eating 유지
#            - 둘 다 없음 → 다음 라벨
        
#         2. medication 예측:
#            - medication 물체 있음 → medication 유지
#            - medication 물체 없음 & eating 물체 있음 → eating
#            - 둘 다 있음 → medication 유지
#            - 둘 다 없음 → 다음 라벨
#     """
    
#     for label in top_k_labels:
#         # Case 1: eating
#         if label == 'eating':
#             if has_eating_obj:
#                 # eating 물체 있음 → eating 유지
#                 return 'eating'
#             elif has_medication_obj and not has_eating_obj:
#                 # eating 물체 없고 medication 물체만 있음 → medication
#                 return 'medication'
#             # 둘 다 없거나, 둘 다 있으면 다음 라벨로
#             continue
        
#         # Case 2: medication
#         elif label == 'medication':
#             if has_medication_obj:
#                 # medication 물체 있음 → medication 유지
#                 return 'medication'
#             elif has_eating_obj and not has_medication_obj:
#                 # medication 물체 없고 eating 물체만 있음 → eating
#                 return 'eating'
#             # 둘 다 없거나, 둘 다 있으면 다음 라벨로
#             continue
        
#         # 다른 라벨은 그대로 반환
#         else:
#             return label
    
#     # 모든 top-k를 통과하지 못하면 background
#     return 'background'

def apply_context_constraint(top_k_labels, top_k_scores, has_medication_obj, has_eating_obj):
    """
    Object detection 결과로 라벨 보정 (원래 예측 존중)
    
    Rules:
        1. eating 예측:
           - eating 물체 O, medication 물체 O → eating 유지
           - eating 물체 O, medication 물체 X → eating 유지
           - eating 물체 X, medication 물체 O → medication으로 변경
           - eating 물체 X, medication 물체 X → eating 유지
        
        2. medication 예측:
           - medication 물체 O, eating 물체 O → medication 유지
           - medication 물체 O, eating 물체 X → medication 유지
           - medication 물체 X, eating 물체 O → eating으로 변경
           - medication 물체 X, eating 물체 X → medication 유지
        
        3. 다른 라벨: 그대로 반환
    """
    
    for label in top_k_labels:
        # Case 1: eating
        if label == 'eating':
            # eating 물체 없고 medication 물체만 있을 때만 변경
            if not has_eating_obj and has_medication_obj:
                return 'medication'
            # 나머지 모든 경우 eating 유지
            return 'eating'
        
        # Case 2: medication
        elif label == 'medication':
            # medication 물체 없고 eating 물체만 있을 때만 변경
            if not has_medication_obj and has_eating_obj:
                return 'eating'
            # 나머지 모든 경우 medication 유지
            return 'medication'
        
        # 다른 라벨은 그대로 반환
        else:
            return label
    
    # 모든 top-k를 통과하지 못하면 background
    return 'background'


def detect_falling(bbox_history, fps, 
                   threshold_y1=100, threshold_y2=80, 
                   window_sec=1.0, min_speed=100):
    """
    1초 window 내에서 bbox 상단과 하단 모두 빠르게 아래로 이동하면 falling
    천천히 이동하면 walking, 하단이 고정되면 exercising
    
    Args:
        bbox_history: List[(timestamp, bbox)]
        fps: frame rate
        threshold_y1: 상단 y 좌표 변화 임계값 (픽셀)
        threshold_y2: 하단 y 좌표 변화 임계값 (픽셀)
        window_sec: 분석 시간 윈도우
        min_speed: 최소 속도 (픽셀/초) - 이보다 빠르면 falling
    
    Returns:
        is_falling: bool
    """
    if len(bbox_history) < 2:
        return False
    
    # 최근 window_sec 내의 bbox만 추출
    current_time = bbox_history[-1][0]
    recent_boxes = [(t, box) for t, box in bbox_history 
                    if current_time - t <= window_sec]
    
    if len(recent_boxes) < 2:
        return False
    
    # 첫 bbox와 마지막 bbox 비교
    first_time, first_box = recent_boxes[0]
    last_time, last_box = recent_boxes[-1]
    time_diff = last_time - first_time
    
    if time_diff <= 0:
        return False
    
    # 상단(y1)과 하단(y2) 변화량
    y1_change = last_box[1] - first_box[1]  # 양수면 아래로 이동
    y2_change = last_box[3] - first_box[3]  # 양수면 아래로 이동
    
    # 속도 계산 (픽셀/초)
    y1_speed = y1_change / time_diff
    y2_speed = y2_change / time_diff
    
    # Falling 조건: 
    # 1. 상단도 아래로 + 하단(발)도 아래로
    # 2. 빠른 속도 (walking보다 빠름)
    if (y1_change > threshold_y1 and y2_change > threshold_y2 and
        y1_speed > min_speed and y2_speed > min_speed):
        return True
    
    return False


def detect_static_after_falling(bbox_history, fps, 
                                static_duration=2.0, 
                                position_threshold=20, 
                                size_threshold=0.1):
    """
    Falling 이후 2초 이상 bbox가 거의 변하지 않으면 sleeping으로 판단
    
    Args:
        bbox_history: List[(timestamp, bbox)]
        fps: frame rate
        static_duration: 정적 상태 판단 기준 시간 (초)
        position_threshold: 중심점 이동 임계값 (픽셀)
        size_threshold: 크기 변화 비율 임계값
    
    Returns:
        is_static_sleeping: bool
    """
    if len(bbox_history) < 2:
        return False
    
    # 최근 static_duration 내의 bbox만 추출
    current_time = bbox_history[-1][0]
    recent_boxes = [(t, box) for t, box in bbox_history 
                    if current_time - t <= static_duration]
    
    if len(recent_boxes) < int(fps * static_duration * 0.5):  # 최소 절반 이상의 프레임 필요
        return False
    
    # 첫 bbox와 마지막 bbox 비교
    first_time, first_box = recent_boxes[0]
    last_time, last_box = recent_boxes[-1]
    time_diff = last_time - first_time
    
    # 2초 이상 지속되지 않으면 False
    if time_diff < static_duration:
        return False
    
    # 중심점 계산
    first_center_x = (first_box[0] + first_box[2]) / 2
    first_center_y = (first_box[1] + first_box[3]) / 2
    last_center_x = (last_box[0] + last_box[2]) / 2
    last_center_y = (last_box[1] + last_box[3]) / 2
    
    # 중심점 이동 거리
    center_movement = ((last_center_x - first_center_x)**2 + 
                       (last_center_y - first_center_y)**2)**0.5
    
    # 크기 변화율
    first_area = (first_box[2] - first_box[0]) * (first_box[3] - first_box[1])
    last_area = (last_box[2] - last_box[0]) * (last_box[3] - last_box[1])
    size_change_ratio = abs(last_area - first_area) / first_area if first_area > 0 else 1.0
    
    # 정적 상태 판단: 위치 거의 안 움직이고 & 크기 거의 안 변함
    if center_movement < position_threshold and size_change_ratio < size_threshold:
        return True
    
    return False


class TorchVisionVideoClassifier:
    """TorchVision video classifier"""
    
    from torchvision.models.video import (
        MViT_V1_B_Weights, MViT_V2_S_Weights, R3D_18_Weights, S3D_Weights,
        Swin3D_B_Weights, Swin3D_T_Weights, mvit_v1_b, mvit_v2_s,
        r3d_18, s3d, swin3d_b, swin3d_t,
    )

    model_name_to_model_and_weights = {
        "s3d": (s3d, S3D_Weights.DEFAULT),
        "r3d_18": (r3d_18, R3D_18_Weights.DEFAULT),
        "swin3d_t": (swin3d_t, Swin3D_T_Weights.DEFAULT),
        "swin3d_b": (swin3d_b, Swin3D_B_Weights.DEFAULT),
        "mvit_v1_b": (mvit_v1_b, MViT_V1_B_Weights.DEFAULT),
        "mvit_v2_s": (mvit_v2_s, MViT_V2_S_Weights.DEFAULT),
    }

    def __init__(self, model_name: str, device: str | torch.device = ""):
        if model_name not in self.model_name_to_model_and_weights:
            raise ValueError(f"Invalid model name '{model_name}'")
        model, self.weights = self.model_name_to_model_and_weights[model_name]
        self.device = select_device(device)
        self.model = model(weights=self.weights).to(self.device).eval()

    @staticmethod
    def available_model_names() -> list[str]:
        return list(TorchVisionVideoClassifier.model_name_to_model_and_weights.keys())

    def preprocess_crops_for_video_cls(self, crops: list[np.ndarray], input_size: list[int] = None) -> torch.Tensor:
        if input_size is None:
            input_size = [224, 224]
        from torchvision.transforms import v2
        transform = v2.Compose([
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize(input_size, antialias=True),
            v2.Normalize(mean=self.weights.transforms().mean, std=self.weights.transforms().std),
        ])
        processed_crops = [transform(torch.from_numpy(crop).permute(2, 0, 1)) for crop in crops]
        return torch.stack(processed_crops).unsqueeze(0).permute(0, 2, 1, 3, 4).to(self.device)

    def __call__(self, sequences: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.model(sequences)

    def postprocess(self, outputs: torch.Tensor) -> tuple[list[str], list[float], list[str]]:
        pred_labels, pred_confs, original_labels = [], [], []
        for output in outputs:
            pred_class = output.argmax(0).item()
            original_label = self.weights.meta["categories"][pred_class]
            mapped_label = LABEL_MAPPING.get(original_label, original_label)
            pred_conf = output.softmax(0)[pred_class].item()
            original_labels.append(original_label)
            pred_labels.append(mapped_label)
            pred_confs.append(pred_conf)
        return pred_labels, pred_confs, original_labels


class HuggingFaceVideoClassifier:
    """Zero-shot video classifier using Hugging Face"""
    
    def __init__(self, labels: list[str], model_name: str = "microsoft/xclip-base-patch16-zero-shot",
                 device: str | torch.device = "", fp16: bool = False):
        self.fp16 = fp16
        self.labels = labels
        self.device = select_device(device)
        self.processor = AutoProcessor.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(self.device)
        if fp16:
            model = model.half()
        self.model = model.eval()

    def preprocess_crops_for_video_cls(self, crops: list[np.ndarray], input_size: list[int] = None) -> torch.Tensor:
        if input_size is None:
            input_size = [224, 224]
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Lambda(lambda x: x.float() / 255.0),
            transforms.Resize(input_size),
            transforms.Normalize(
                mean=self.processor.image_processor.image_mean,
                std=self.processor.image_processor.image_std
            ),
        ])
        processed_crops = [transform(torch.from_numpy(crop).permute(2, 0, 1)) for crop in crops]
        output = torch.stack(processed_crops).unsqueeze(0).to(self.device)
        if self.fp16:
            output = output.half()
        return output

    def __call__(self, sequences: torch.Tensor) -> torch.Tensor:
        input_ids = self.processor(text=self.labels, return_tensors="pt", padding=True)["input_ids"].to(self.device)
        inputs = {"pixel_values": sequences, "input_ids": input_ids}
        with torch.inference_mode():
            outputs = self.model(**inputs)
        return outputs.logits_per_video

    def postprocess(self, outputs: torch.Tensor) -> tuple[list[list[str]], list[list[float]], list[list[str]]]:
        pred_labels, pred_confs, original_labels = [], [], []
        with torch.no_grad():
            probs = outputs.softmax(dim=-1)
        for prob in probs:
            top5_indices = prob.topk(5).indices.tolist()
            top5_labels, top5_confs, top5_originals = [], [], []
            for idx in top5_indices:
                original_label = self.labels[idx]
                mapped_label = LABEL_MAPPING.get(original_label, original_label)
                confidence = prob[idx].item()
                top5_originals.append(original_label)
                top5_labels.append(mapped_label)
                top5_confs.append(confidence)
            original_labels.append(top5_originals)
            pred_labels.append(top5_labels)
            pred_confs.append(top5_confs)
        return pred_labels, pred_confs, original_labels


def crop_and_pad(frame: np.ndarray, box: list[float], margin_percent: int) -> np.ndarray:
    """Crop box with margin and take square crop"""
    x1, y1, x2, y2 = map(int, box)
    w, h = x2 - x1, y2 - y1
    margin_x, margin_y = int(w * margin_percent / 100), int(h * margin_percent / 100)
    x1, y1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
    x2, y2 = min(frame.shape[1], x2 + margin_x), min(frame.shape[0], y2 + margin_y)
    size = max(y2 - y1, x2 - x1)
    center_y, center_x = (y1 + y2) // 2, (x1 + x2) // 2
    half_size = size // 2
    square_crop = frame[
        max(0, center_y - half_size):min(frame.shape[0], center_y + half_size),
        max(0, center_x - half_size):min(frame.shape[1], center_x + half_size),
    ]
    return cv2.resize(square_crop, (224, 224), interpolation=cv2.INTER_LINEAR)


def run(weights: str = "yolo11n.pt", device: str = "", source: str = "",
        output_path: str | None = None, crop_margin_percentage: int = 10,
        num_video_sequence_samples: int = 8, skip_frame: int = 2,
        video_cls_overlap_ratio: float = 0.25, fp16: bool = False,
        video_classifier_model: str = "microsoft/xclip-base-patch32",
        labels: list[str] = None, export_activitynet_json: str | None = None,
        min_seg_dur: float = 0.5, gt_json: str | None = None) -> None:
    """Run action recognition pipeline"""
    
    if labels is None:
        labels = ["walking", "running", "brushing teeth"]

    # Initialize
    device = select_device(device)
    yolo_model = YOLO(weights).to(device)
    if video_classifier_model in TorchVisionVideoClassifier.available_model_names():
        print("Using TorchVision classifier")
        video_classifier = TorchVisionVideoClassifier(video_classifier_model, device=device)
    else:
        video_classifier = HuggingFaceVideoClassifier(labels, model_name=video_classifier_model, device=device, fp16=fp16)

    # Video capture
    if source.startswith("http"):
        source = get_best_youtube_url(source)
    cap = cv2.VideoCapture(source)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # GT/Overlay 초기화
    gt_loader = GTLabelLoader(gt_json) if gt_json else GTLabelLoader(None)
    overlay = RealtimeOverlay(has_gt=bool(gt_json))

    seq_len_frames = max(1, num_video_sequence_samples * max(1, skip_frame))
    stride_frames = max(1, int(seq_len_frames * (1.0 - video_cls_overlap_ratio)))

    # Track별로 저장
    pred_runs_by_track = defaultdict(list)
    last_pred = {}
    track_history = defaultdict(list)
    bbox_history = defaultdict(list)  # 추가: bbox 시간별 히스토리

    # ★ NEW: 각 track의 최종 라벨 저장용
    final_label_by_tid = {}  # tid -> final_label
    
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    frame_counter = 0
    crops_to_infer, track_ids_to_infer, boxes_to_infer = [], [], []
    
    # 통계 (확장)
    constraint_stats = {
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

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        frame_counter += 1

        # Tracking
        results = yolo_model.track(frame, persist=True, 
                                #    tracker="botsort.yaml",     # 빠른 움직임에 강함, but 느림
                                     tracker="bytetrack.yaml",   # "낮은 신뢰도(low-confidence)의 탐지 결과도 버리지 않는" 알고리즘
                                   classes=[0], conf=0.1, verbose=False)
        annotator = Annotator(frame, line_width=3, font_size=4, pil=False)
        boxes_obj = results[0].boxes

        if getattr(boxes_obj, "is_track", False) and (boxes_obj.id is not None):
            boxes = boxes_obj.xyxy.cpu().numpy()
            track_ids = boxes_obj.id.cpu().numpy()
            confs_det = boxes_obj.conf.cpu().numpy() if hasattr(boxes_obj, "conf") else None

            # 현재 프레임의 전체 track 수
            num_tracks_in_frame = len(track_ids)

            if frame_counter % skip_frame == 0:
                crops_to_infer, track_ids_to_infer, boxes_to_infer = [], [], []

            for box, track_id in zip(boxes, track_ids):
                if frame_counter % skip_frame == 0:
                    crop = crop_and_pad(frame, box, crop_margin_percentage)
                    track_history[track_id].append(crop)
                if len(track_history[track_id]) > num_video_sequence_samples:
                    track_history[track_id].pop(0)
                if len(track_history[track_id]) == num_video_sequence_samples and frame_counter % skip_frame == 0:
                    crops = video_classifier.preprocess_crops_for_video_cls(track_history[track_id])
                    crops_to_infer.append(crops)
                    track_ids_to_infer.append(int(track_id))
                    boxes_to_infer.append(box)

            # Inference
            if (frame_counter % skip_frame == 0) and (frame_counter % stride_frames == 0) and crops_to_infer:
                crops_batch = torch.cat(crops_to_infer, dim=0)
                outputs = video_classifier(crops_batch)
                pred_labels, pred_confs, original_labels = video_classifier.postprocess(outputs)

                center = (frame_counter - seq_len_frames / 2) / fps
                half = (seq_len_frames / 2) / fps
                t0, t1 = max(0.0, center - half), center + half
                
                # 1단계: 현재 시점의 모든 track 라벨 수집
                current_labels = []
                for labs in pred_labels:
                    if isinstance(labs, str):
                        current_labels.append(labs)
                    else:
                        current_labels.append(labs[0])  # top1
                
                # 2단계: Fighting 감지 (한 명이라도 fighting이면)
                has_fighting_global = 'fighting' in current_labels
                
                # 3단계: 각 track별로 완전한 constraint 적용
                # bbox 히스토리 업데이트 (inference 시점의 시간과 bbox 저장)
                for tid, box in zip(track_ids_to_infer, boxes_to_infer):
                    current_time = frame_counter / fps
                    bbox_history[tid].append((current_time, box))
                    # 2초 이상 오래된 히스토리 제거
                    bbox_history[tid] = [(t, b) for t, b in bbox_history[tid] 
                                        if current_time - t <= 2.0]

                for tid, labs, confs, origs, box in zip(track_ids_to_infer, pred_labels, pred_confs, original_labels, boxes_to_infer):
                    if isinstance(labs, str):
                        labs, confs = [labs], [confs]
                    
                    original_label = labs[0]
                    final_label = None
                    
                    # Falling 감지 (최우선)
                    is_falling_detected = detect_falling(bbox_history[tid], fps)
                    if is_falling_detected:
                        final_label = 'falling'
                        if original_label != 'falling':
                            constraint_stats['falling_bbox_detected'] = constraint_stats.get('falling_bbox_detected', 0) + 1
                    

                    # ========== 새로 추가: Falling → Sleeping 체크 ==========
                    # Falling으로 예측되었지만 2초 이상 정적 상태면 sleeping으로 변경
                    if final_label == 'falling':
                        is_static = detect_static_after_falling(bbox_history[tid], fps)
                        if is_static:
                            final_label = 'sleeping'
                            constraint_stats['falling_to_sleeping'] = constraint_stats.get('falling_to_sleeping', 0) + 1


                    # ===== Fighting 최우선 체크 =====
                    if final_label is None and has_fighting_global and num_tracks_in_frame >= 2:
                        final_label = 'fighting'
                        if original_label != 'fighting':
                            constraint_stats['fighting_global'] += 1
                    
                    # ===== Top-k 순회 (모든 constraint 적용) =====
                    else:
                        # Object detection (한 번만 수행)
                        has_med_obj, has_eat_obj = detect_context_objects(frame, box, yolo_model, device)
                        
                        # Bbox 비율 (한 번만 계산)
                        bbox_ratio = (box[2] - box[0]) / (box[3] - box[1]) if (box[3] - box[1]) > 0 else 0.0
                        
                        # Top-k 순회
                        for candidate in labs:
                            # ----- Sleeping -----
                            if candidate == 'sleeping':
                                if bbox_ratio > 1.2:
                                    # 누운 자세 → sleeping 확정
                                    final_label = 'sleeping'
                                    constraint_stats['sleeping_lying_confirmed'] += 1
                                    break
                                elif bbox_ratio < (1.0 / 1.6):
                                    # 서있는 자세 → sleeping 무효, 다음 라벨
                                    constraint_stats['sleeping_standing_skipped'] += 1
                                    continue
                                else:
                                    # 애매한 자세 (앉은 자세 등) → sleeping 유효
                                    final_label = 'sleeping'
                                    break
                            
                            # ----- Eating -----
                            elif candidate == 'eating':
                                if has_eat_obj:
                                    # Eating object 있음 → eating 확정
                                    final_label = 'eating'
                                    break
                                elif has_med_obj and 'medication' in labs[:3]:
                                    # Medication object 있고 medication이 top-3 → medication
                                    final_label = 'medication'
                                    if original_label == 'eating':
                                        constraint_stats['eating_to_med'] += 1
                                    break
                                else:
                                    # 둘 다 없음 → eating 무효, 다음 라벨
                                    if original_label == 'eating':
                                        constraint_stats['eating_to_other'] += 1
                                    continue
                            
                            # ----- Medication -----
                            elif candidate == 'medication':
                                if has_med_obj:
                                    # Medication object 있음 → medication 확정
                                    final_label = 'medication'
                                    break
                                elif has_eat_obj and 'eating' in labs[:3]:
                                    # Eating object 있고 eating이 top-3 → eating
                                    final_label = 'eating'
                                    if original_label == 'medication':
                                        constraint_stats['med_to_eating'] += 1
                                    break
                                else:
                                    # 둘 다 없음 → medication 무효, 다음 라벨
                                    if original_label == 'medication':
                                        constraint_stats['med_to_other'] += 1
                                    continue
                            
                            # ----- Resting -----
                            elif candidate == 'resting':
                                # Resting은 보완 체크
                                if has_med_obj and 'medication' in labs:
                                    final_label = 'medication'
                                    if original_label == 'resting':
                                        constraint_stats['resting_to_med'] += 1
                                    break
                                elif has_eat_obj and 'eating' in labs:
                                    final_label = 'eating'
                                    if original_label == 'resting':
                                        constraint_stats['resting_to_eating'] += 1
                                    break
                                else:
                                    # Object 없으면 resting 유지
                                    final_label = 'resting'
                                    break
                            
                            # ----- Fighting (여기까지 왔다면 1명 또는 top-k에만 있는 경우) -----
                            elif candidate == 'fighting':
                                # 이미 위에서 체크했으므로 skip
                                continue
                            
                            # ----- 다른 라벨 (walking, exercising, falling 등) -----
                            else:
                                final_label = candidate
                                break
                    
                    # 모든 top-k를 통과하지 못하면 background
                    if final_label is None:
                        final_label = 'background'
                        constraint_stats['total_background'] += 1

                    # ★ NEW: 이 시점의 최종 라벨을 track별로 보관
                    final_label_by_tid[int(tid)] = final_label
                    
                    # Track별 저장
                    pred_runs_by_track[tid].append({
                        "t0": t0, 
                        "t1": t1,
                        "label": final_label,
                        "score": float(confs[0]),
                        "bbox": box.tolist(),
                        "top_k_labels": labs,
                        "top_k_scores": confs,
                        "num_tracks": num_tracks_in_frame
                    })
                    last_pred[int(tid)] = (labs, confs, origs)

            # Overlay
            for i, (box, tid) in enumerate(zip(boxes, track_ids)):
                tid = int(tid)

                # ★ CHANGE: constraint 적용 완료된 최종 라벨을 그대로 사용
                display = final_label_by_tid.get(tid, "")

                annotator.box_label(box, display, color=(0, 0, 255))


        frame = annotator.result()

        # ★ 우측 상단 GT vs Pred (bbox 위에 뜨는 final_label과 동일한 값 사용)
        current_time = frame_counter / fps
        gt_now = gt_loader.get_label_at_time(current_time) if gt_loader.annotations else None

        # === [수정된 부분] 현재 프레임에 잡힌 트랙만으로 Pred 계산 ===
        active_tids = set()
        if getattr(boxes_obj, "is_track", False) and (boxes_obj.id is not None):
            active_tids = {int(t) for t in boxes_obj.id.cpu().numpy().tolist()}

        # 지금 프레임에 없는 트랙은 제거 (이전 프레임 잔류 방지)
        for tid in list(final_label_by_tid.keys()):
            if tid not in active_tids:
                del final_label_by_tid[tid]

        # 활성 트랙의 final_label만 사용해서 Pred 결정
        active_labels = [final_label_by_tid[tid] for tid in active_tids if tid in final_label_by_tid]
        pred_now = Counter(active_labels).most_common(1)[0][0] if active_labels else None

        # 오버레이 표시
        frame = overlay.render_top_info(frame, current_time, gt_now, pred_now)


        if out:
            out.write(frame)
        # cv2.namedWindow("YOLOv8 Tracking", cv2.WINDOW_NORMAL)
        # cv2.resizeWindow("YOLOv8 Tracking", 1024, 768)
        # cv2.imshow("YOLOv8 Tracking", frame)
        # if cv2.waitKey(1) & 0xFF == ord("q"):
        #     break

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

    # 통계 출력 (확장)
    print(f"\n{'='*70}")
    print(f"[CONSTRAINT CORRECTION STATS]")
    print(f"{'='*70}")
    print(f"\n[Fighting Constraint]")
    print(f"  Global fighting detected → all tracks: {constraint_stats['fighting_global']}")
    
    print(f"\n[Eating/Medication Constraint]")
    print(f"  eating → medication (med object): {constraint_stats['eating_to_med']}")
    print(f"  eating → other (no object): {constraint_stats['eating_to_other']}")
    print(f"  medication → eating (eat object): {constraint_stats['med_to_eating']}")
    print(f"  medication → other (no object): {constraint_stats['med_to_other']}")
    
    print(f"\n[Resting Constraint]")
    print(f"  resting → medication (med object): {constraint_stats['resting_to_med']}")
    print(f"  resting → eating (eat object): {constraint_stats['resting_to_eating']}")
    
    print(f"\n[Sleeping Constraint]")
    print(f"  sleeping confirmed (lying, ratio > 1.2): {constraint_stats['sleeping_lying_confirmed']}")
    print(f"  sleeping skipped (standing, ratio < 0.67): {constraint_stats['sleeping_standing_skipped']}")
    
    print(f"\n[Falling Constraint]")
    print(f"  Falling detected by bbox motion: {constraint_stats.get('falling_bbox_detected', 0)}")
    print(f"  Falling → Sleeping (static 2s+): {constraint_stats.get('falling_to_sleeping', 0)}")

    print(f"\n[Background]")
    print(f"  Total background (all top-k failed): {constraint_stats['total_background']}")
    print(f"{'='*70}\n")

    # Track별 병합 후 저장
    if export_activitynet_json:
        annotations = merge_track_predictions(pred_runs_by_track, min_dur=min_seg_dur)
        video_id = Path(source).stem if isinstance(source, str) else "video"
        save_activitynet_json(annotations, video_id, export_activitynet_json, fps)
        print(f"[PRED] saved JSON -> {export_activitynet_json} (annotations={len(annotations)})")


def parse_opt() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="yolo11n.pt")
    parser.add_argument("--device", default="")
    parser.add_argument("--source", type=str, default="")
    parser.add_argument("--output-path", type=str, default="./output_video/output_video.mp4")
    parser.add_argument("--crop-margin-percentage", type=int, default=10)
    parser.add_argument("--num-video-sequence-samples", type=int, default=8)
    parser.add_argument("--skip-frame", type=int, default=2)
    parser.add_argument("--video-cls-overlap-ratio", type=float, default=0.25)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--video-classifier-model", type=str, default="microsoft/xclip-base-patch32")
    parser.add_argument("--labels", nargs="+", type=str, default=["dancing", "singing a song"])
    parser.add_argument("--export-activitynet-json", type=str, default=None)
    parser.add_argument("--min-seg-dur", type=float, default=0.5)
    parser.add_argument("--gt-json", type=str, default=None, help="ActivityNet 형식 GT json 경로")
    return parser.parse_args()


def main(opt: argparse.Namespace) -> None:
    run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)