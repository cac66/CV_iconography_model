import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. CUDA_VISIBLE_DEVICES로 가린 뒤에는 torch에서 'cuda:0'이 곧 물리 GPU 3이다.

import sys

# 한글 로그 문자열의 em-dash(—) 등이 Windows 콘솔 기본 코드페이지(cp949)에서 UnicodeEncodeError로
# 죽는 것을 막는다. Jupyter(ipykernel)는 sys.stdout에 reconfigure가 없을 수 있어 hasattr로 가드한다.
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

# 평가/추론용 데이터 루트. 기본값은 홈 디렉터리 하위지만, 환경변수로 덮어쓸 수 있다
# (Colab에서는 demo.ipynb가 받은 eval_data/ 폴더를 가리키도록 설정한다):
# CV_ART_DATA_ROOT=/path/to/eval_data python ...
# notebooks/01_collect.ipynb, 02_label_dedup.ipynb, 03_report.ipynb도 동일한 기본값/환경변수를 쓴다.
DATA_ROOT = Path(os.environ.get("CV_ART_DATA_ROOT", str(Path.home() / "cv_art_data" / "iconography_data")))

DEART_CLASSES_JSON = DATA_ROOT / "T1_deart" / "deart_classes.json"

# ---- 모델 산출물 (학습 후 생성됨) ----
RUNS_DIR = ICONOGRAPHY_ROOT / "runs"
DETECTOR_WEIGHTS = RUNS_DIR / "detector" / "weights" / "best.pt"
CLASSIFIER_CKPT_DIR = RUNS_DIR / "subject_classifier"
CLASSIFIER_CKPT = CLASSIFIER_CKPT_DIR / "best_classifier.pt"

# ---- 모델/추론 설정 (plan §3, §4, §6) ----
SIGLIP_MODEL_NAME = "google/siglip-base-patch16-224"
SIGLIP_EMBED_DIM = 768

TAU_STYLE = 0.35          # top1.prob < TAU_STYLE 이면 style을 'uncertain'으로 바꾼다 (plan §3)

# 체크포인트(best_classifier.pt)에 저장된 tau_subject(0.65)는 train.py가 72-subject multi-label
# macro-F1을 최대화하도록 고른 값이라, 실제 abstain 여부 판단(E6_abstention: precision 0.376 /
# recall 0.911)에는 최적이 아니었다 — "주제 있음"을 지나치게 자주 놓치는(과잉 abstain) 쪽으로
# 치우쳐 있었다. src/eval/tune_tau_subject.py로 T2_iconclass val(진짜 negative를 포함하는 유일한
# 학습 데이터)에서 abstain 결정 자체의 precision/recall/F1을 직접 sweep한 결과, tau=0.45가
# abstain-F1(precision 0.869/recall 0.754)과 참고용 multilabel macro-F1(0.258) 양쪽에서 모두
# 최댓값이었다. 체크포인트 파일은 그대로 두고(재학습 없음) 추론 시점에만 이 값으로 덮어쓴다.
# None으로 두면 체크포인트에 저장된 원래 tau_subject를 그대로 쓴다.
TAU_SUBJECT_OVERRIDE = 0.45

YOLO_SCORE_THRESHOLD = 0.25     # YOLO 탐지 결과 없음으로 보는 기준 (plan §6.1 ②)
AUX_BOX_THRESHOLD = 0.35        # Grounding DINO '추가 탐지(설명용)' 패스 threshold — recall 우선, 틀려도 이름만 표시됨
AUX_VERIFY_BOX_THRESHOLD = 0.45 # Grounding DINO '검증' 패스 threshold — precision 우선 (abstain 판정에 직접 영향)
AUX_PROMPT_CHUNK_SIZE = 3       # Grounding DINO text token 한도에 맞춘 prompt 묶음 크기 (plan §6.1)

STRONG_SYMBOL_CATEGORIES = {"Strong symbol candidate", "Subject identifier"}  # plan §4 객체 표시 규칙 2
MAX_DISPLAYED_OBJECTS = 10      # 표시 객체 수 상한(top-N, 2026-12 개정) — 기존 FALLBACK_TOP_K(5)를 통합/대체
ICONOGRAPHIC_DISPLAY_BONUS = 0.15  # 표시 순위 산정 시 YOLO/검증으로 확인된 도상학적 객체에 주는 가산점
DEDUP_IOU_THRESHOLD = 0.5       # YOLO/DINO가 같은 물체를 중복 탐지했을 때 병합 기준 IoU

NEGATIVE_ICONCLASS_PREFIXES = ("25H", "61B", "41E")  # 풍경/초상/정물 (plan §4.T2)

# 2026-12: DINO 검증 패스 on/off (진단용). E6 abstention에서 fp가 급증하는 회귀가 관찰돼
# (precision 0.855 -> 0.61~0.68), 검증이 멀쩡한 top1~3도 과도하게 기각하는지 분리 확인하기 위함.
# False로 두면 pipeline.py가 검증을 건너뛰고 분류기의 top1을 그대로 쓴다(2026-12 이전 동작).
ENABLE_DINO_VERIFICATION = True

# 2026-12 모델 개선: subject classifier 추론 시 logit adjustment (Menon et al., 2021 longtail 보정).
# logit_adjusted = logit - LOGIT_ADJ_TAU * log(prior_c)  (prior_c: 학습 데이터에서 subject c의 양성 빈도)
# 흔한 라벨(virgin_mary/paul/adoration_magi 등)이 애매한 장면까지 과점유하는 현상을 재학습 없이 완화한다.
# subject_priors.json이 없으면(아직 compute_subject_priors.py를 안 돌렸으면) 자동으로 비활성화된다.
# 0으로 두면 완전히 끈다 — tune_tau_subject.py처럼 값(0, 0.5, 1.0, 1.5 등)을 바꿔가며 E5/E6에서 sweep 권장.
LOGIT_ADJ_TAU = 1.0
SUBJECT_PRIORS_JSON = CLASSIFIER_CKPT_DIR / "subject_priors.json"

# 이 화풍으로 분류되면 애초에 종교/신화 도상학적 주제가 있을 수 없다고 보고,
# Detector/Grounding DINO/Subject classifier/사전 조회를 전부 생략하고 Style(+주제 없음)만 반환한다.
# "Abstract Expressionism"은 style_model/data/meta.json의 merged_from에 따라
# Action Painting/Color Field Painting까지 포함하는 포괄적 추상화 클래스다.
NON_ICONOGRAPHIC_STYLES = {"Cubism", "Abstract Expressionism"}
