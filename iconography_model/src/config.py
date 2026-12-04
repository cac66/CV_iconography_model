import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # GPU 3번으로 고정함

import sys

# Windows 콘솔(cp949)에서 한글/특수문자 로그가 깨지지 않도록 UTF-8로 재설정함
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import torch
from pathlib import Path

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ---- 경로 ----
REPO_ROOT = Path(__file__).resolve().parents[2]
ICONOGRAPHY_ROOT = REPO_ROOT / "iconography_model"
DATASET_DIR = ICONOGRAPHY_ROOT / "dataset"
MAPPINGS_DIR = DATASET_DIR / "mappings"
DICTIONARY_XLSX = DATASET_DIR / "ArtInsight_iconography_dictionary_EN.xlsx"

STYLE_MODEL_ROOT = REPO_ROOT / "style_model"
STYLE_MODEL_DATA_DIR = STYLE_MODEL_ROOT / "data"

# 평가/추론용 데이터 루트. CV_ART_DATA_ROOT 환경변수로 덮어쓸 수 있음
DATA_ROOT = Path(os.environ.get("CV_ART_DATA_ROOT", str(Path.home() / "cv_art_data" / "iconography_data")))

DEART_CLASSES_JSON = DATA_ROOT / "T1_deart" / "deart_classes.json"

# ---- 모델 산출물 ----
RUNS_DIR = ICONOGRAPHY_ROOT / "runs"
DETECTOR_WEIGHTS = RUNS_DIR / "detector" / "weights" / "best.pt"
CLASSIFIER_CKPT_DIR = RUNS_DIR / "subject_classifier"
CLASSIFIER_CKPT = CLASSIFIER_CKPT_DIR / "best_classifier.pt"

# ---- 모델/추론 설정 ----
SIGLIP_MODEL_NAME = "google/siglip-base-patch16-224"
SIGLIP_EMBED_DIM = 768

TAU_STYLE = 0.35          # top1 확신도가 이 값 미만이면 style을 'uncertain'으로 처리함

# abstain 판단 임계값. 체크포인트 저장값(0.65) 대신 이 값으로 덮어써서 씀(재학습 불필요)
TAU_SUBJECT_OVERRIDE = 0.45

YOLO_SCORE_THRESHOLD = 0.25      # 이 미만이면 YOLO 탐지 결과 없음으로 처리함
AUX_BOX_THRESHOLD = 0.35         # Grounding DINO 추가 탐지(설명용) 패스 threshold
AUX_VERIFY_BOX_THRESHOLD = 0.45  # Grounding DINO 검증 패스 threshold
AUX_PROMPT_CHUNK_SIZE = 3        # Grounding DINO 프롬프트를 이 개수씩 묶어서 호출함

STRONG_SYMBOL_CATEGORIES = {"Strong symbol candidate", "Subject identifier"}  # 강한 상징으로 간주하는 사전 카테고리
MAX_DISPLAYED_OBJECTS = 10        # 표시 객체 수 상한
ICONOGRAPHIC_DISPLAY_BONUS = 0.15 # 표시 순위 산정 시 YOLO/검증 통과 객체에 주는 가산점
DEDUP_IOU_THRESHOLD = 0.5         # 같은 물체 중복 탐지 병합 기준 IoU

NEGATIVE_ICONCLASS_PREFIXES = ("25H", "61B", "41E")  # 풍경/초상/정물 negative 코드

ENABLE_DINO_VERIFICATION = False  # DINO 식별 단서 검증 패스 on/off
LOGIT_ADJ_TAU = 0                 # subject classifier logit adjustment 강도(0=비활성화)
SUBJECT_PRIORS_JSON = CLASSIFIER_CKPT_DIR / "subject_priors.json"  # logit adjustment용 subject 빈도 파일

# 이 화풍이면 도상학적 주제가 있을 수 없다고 보고 탐지/분류/사전 조회를 생략함
NON_ICONOGRAPHIC_STYLES = {"Cubism", "Abstract Expressionism"}
