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

# 2026-12: DINO 검증 패스 on/off (실험 결과로 확정됨 — 기본 False).
# E6 abstention 2x2 스윕(sweep_abstention.py) 결과, 검증을 켜면 멀쩡한 top1~3도 과도하게
# 기각해 fp가 급증하고 F1이 항상 더 나빴다(예: noverify_nologitadj F1=0.7745 vs
# verify_nologitadj F1=0.7251). 그래서 기본값을 False로 확정했다 — 필요하면 진단용으로만 True.
ENABLE_DINO_VERIFICATION = False

# 2026-12 모델 개선: subject classifier 추론 시 logit adjustment (Menon et al., 2021 longtail 보정).
# logit_adjusted = logit - LOGIT_ADJ_TAU * log(prior_c - mean(log prior))  (중심화 버전, infer.py 참고)
# E6 2x2 스윕 결과, 중심화 버그를 고친 뒤에도 tau=1.0은 계속 끄는 것보다 나빴다
# (noverify_logitadj F1=0.7151 vs noverify_nologitadj F1=0.7745). 그래서 기본값을 0(비활성화)으로
# 확정했다 — 하드 네거티브 재학습만 반영한 상태가 지금까지 테스트한 조합 중 최선(F1 0.7745,
# baseline 0.7492 대비 개선). 더 작은 tau(0.3~0.5)로 재시도해볼 여지는 남아 있다(미시도).
LOGIT_ADJ_TAU = 0
SUBJECT_PRIORS_JSON = CLASSIFIER_CKPT_DIR / "subject_priors.json"

# 이 화풍으로 분류되면 애초에 종교/신화 도상학적 주제가 있을 수 없다고 보고,
# Detector/Grounding DINO/Subject classifier/사전 조회를 전부 생략하고 Style(+주제 없음)만 반환한다.
# "Abstract Expressionism"은 style_model/data/meta.json의 merged_from에 따라
# Action Painting/Color Field Painting까지 포함하는 포괄적 추상화 클래스다.
NON_ICONOGRAPHIC_STYLES = {"Cubism", "Abstract Expressionism"}
