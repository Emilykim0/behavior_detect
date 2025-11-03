# 👁️‍🧠 Elderly Activity & Abnormal-Behavior Recognition Project

## 📌 프로젝트 개요

- **주제:** 노인 일상행동 및 이상행동 인식 모델 개발  
- **데이터 구성:** ETRI-3D + 시니어 이상행동 데이터셋 통합  
- **모델 기반:** YOLOv11 (사람 검출) + 행동 분류 모델 (8종 행동)  
- **평가 방식:** 프레임 단위 예측을 1초 윈도우(0.5초 간격)로 집계하여 행동 단위 정확도 산출  
- **웹 실행:** Streamlit 기반 (`YOLO-Action-Recognition/streamlit_app.py`)

---

## 📂 폴더 구조

```bash
behavior_detect/
│
├── dataset/
│   ├── eldery_activity/
│   │   ├── ann/             # 어노테이션(JSON)
│   │   ├── video/           # 통합 원본 비디오
│   │   ├── pred/            # 예측 결과 (bbox, 라벨, JSON)
│   │   └── results/         # 평가 및 분석 결과
│   │
│   ├── ETRI_3D/             # ETRI 3D 데이터셋
│   │
│   ├── senior_dataset/      # 시니어 이상행동 데이터셋
│   │   ├── falldown_ann/
│   │   └── falldown_video/
│   │
│   ├── build_etri_concat_v3.py      # ETRI 데이터 병합 스크립트
│   └── senior_concat_trimmed.py     # 시니어 데이터 병합/트리밍 스크립트
│
├── ultralytics/                      # YOLO 모델 및 설정 파일
│
├── YOLO-Action-Recognition/           # 행동 인식 파이프라인
│   ├── action_recognition_pred4.py
│   ├── eval_label_window_score.py
│   ├── streamlit_app.py
│   └── elderly_action_recognition.ipynb
│
├── img/                              # Streamlit 결과 캡처 이미지
│   ├── eating.png
│   ├── exercising.png
│   ├── falling.png
│   ├── fighting.png
│   ├── medication.png
│   ├── resting.png
│   ├── sleeping.png
│   └── walking.png
│
└── README.md                         # 프로젝트 설명 파일
```

---

## 🧩 데이터 개요

- **총 행동 수:** 8종  
  *(일상행동 6종 + 이상행동 2종)*  
- **일상행동:** eating, exercising, medication, resting, sleeping, walking  
- **이상행동:** falling, fighting  
- **윈도우 구조:** 1초 길이, 0.5초 stride  
- **투표 규칙:**  
  - 윈도우 내 프레임 다수결로 라벨 결정  
  - 여러 인물이 감지된 경우, 한 사람이라도 해당 행동이면 윈도우 라벨로 기록  

---

## 🧠 모델 요약

| 구성 요소 | 설명 |
|:---|:---|
| Detection | YOLOv11 기반 사람 검출 |
| Tracking | 프레임 간 객체 추적 (동일 인물 식별 유지) |
| Classification | 영상 시퀀스 기반 행동 분류 |
| Voting | 1초 윈도우 / 0.5초 간격 투표 |
| Output | 라벨별 JSON 및 예측 비디오 생성 |

✅ 최종 채택 파이프라인: **YOLOv11 + 행동 분류기 + 윈도우 기반 투표**

---

## 📈 라벨별 성능 요약

| 행동(Label) | Score |
|:---|:---:|
| **EATING** | 0.823 |
| **EXERCISING** | 0.884 |
| **FALLING** | 0.892 |
| **FIGHTING** | 0.767 |
| **MEDICATION** | 0.783 |
| **RESTING** | 0.841 |
| **SLEEPING** | 0.905 |
| **WALKING** | 0.852 |

---

## 📊 그룹별 성능 요약

| 구분 | 포함 라벨 | 평균 Score |
|:---|:---|:---:|
| **일상행동 (Daily Activities)** | eating, exercising, medication, resting, sleeping, walking | **0.848** |
| **이상행동 (Abnormal Activities)** | falling, fighting | **0.830** |
| **전체 (Overall Macro Average)** | 모든 8종 라벨 | **0.843** |

---

## 🧮 평가 방법

- 모델이 프레임 단위로 예측한 결과를 **1초 윈도우(0.5초 간격)** 로 집계  
- 각 윈도우 내에서 다수결로 행동 라벨을 결정  
- 여러 인원이 감지된 경우, 한 사람이라도 해당 행동이면 해당 윈도우를 그 행동으로 분류  
- 행동별 정확도(Score)는 윈도우 단위 비교로 산출  

---

## 🖥 Streamlit 웹 서비스

- 영상 업로드 후 YOLO 기반 검출 및 행동 분류 결과를 시각적으로 확인  
- 예측 결과를 **윈도우 단위 timeline 형태**로 시각화  
- 각 행동별 구간을 색상으로 구분  
- 예측 JSON 및 비디오 결과 다운로드 가능  

```bash
cd YOLO-Action-Recognition
streamlit run streamlit_app.py
```

---

## 📘 문서 및 코드 안내

| 구분 | 파일명 | 설명 |
|:---|:---|:---|
| 데이터 병합 | `build_etri_concat_v3.py`, `senior_concat_trimmed.py` | 원천 데이터 정제 및 통합 |
| 예측 | `action_recognition_pred4.py` | YOLO + 분류기 추론 파이프라인 |
| 평가 | `eval_label_window_score.py` | 윈도우 기반 라벨별 성능 계산 |
| 분석 노트북 | `elderly_action_recognition.ipynb` | 전체 실험 기록 및 결과 요약 |
| 웹 데모 | `streamlit_app.py` | Streamlit 기반 테스트 UI |

---

## 👩‍💻 제작자

- **이름:** Emily  
- **역할:** 데이터 병합 및 전처리, 행동 인식 모델링, 윈도우 기반 평가 설계, 웹 시각화 구현  

---

## 📌 향후 개선 방향

- 윈도우 기반 라벨링 세분화 및 adaptive stride 적용  
- 이상행동(falling, fighting) 데이터 보강을 통한 민감도 향상  
- Streamlit UI 내 통계 패널 및 행동별 비교 기능 추가  
