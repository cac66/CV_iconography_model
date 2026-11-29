# ArtInsight 도상학(Iconography) 모델

그림(이미지) 한 장을 입력하면 **화풍(style)**, **종교적/신화적/역사적 주제(subject)**, **그 주제를 암시하는
사물**을 찾아내고, 사람이 미리 검증해 둔 사전에서 설명을 그대로 꺼내 보여주는 모델이다. 설계 배경과
평가 결과는 `md/iconography_model_plan.md`, `md/iconography_data_preprocessing_plan.md`,
`md/progress_report.md`에 있다.

**실행 환경은 Google Colab(무료 티어, T4 GPU)이다.** 아래 "빠른 시작"대로 하면 추가 설정 없이 그대로 돌아간다.

---

## 빠른 시작 (Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cac66/CV_iconography_model/blob/main/demo.ipynb)

1. 위 배지를 클릭해 `demo.ipynb`를 Colab에서 연다.
2. 상단 메뉴 **런타임 → 런타임 유형 변경 → GPU**로 바꾼다(없어도 CPU로 동작하지만 느리다).
3. 셀을 **위에서부터 순서대로** 실행한다.
   - 저장소를 clone하고(코드 + 학습된 가중치, Git LFS) 라이브러리를 설치하고 파이프라인을 로드한다.
   - **마지막 셀**: 이미지를 업로드하면 노트북 셀 안에서 바로 탐지된 사물 bbox + 화풍/주제 top-3/사물 설명을 그림으로 보여준다(별도 웹 서버 없음 — 다른 그림을 보고 싶으면 이 셀을 다시 실행).

평가 지표(mAP 등) 재현은 "평가 재현" 절을 참고한다.

노트북 없이 터미널에서 직접 돌리고 싶으면 "설치 및 실행 (수동)" 절을 참고한다.

연산량: 추론 시점에 쓰는 모델(SigLIP base, YOLO11m, ConvNeXt-tiny 화풍 모델, 작은 MLP classifier)은
전부 가볍고 1장씩 forward pass만 하므로, Colab 무료 T4로 전부 여유 있게 돌아간다. 재학습은 지원하지
않는다(아래 "포함되지 않은 것" 참고) — 학습된 가중치로 **추론·평가 재현만** 한다.

---

## 예시 입력 / 출력

입력: 성화(聖畫) 그림 이미지 1장.

출력(`demo.ipynb` 데모 셀 — 왼쪽 bbox 이미지, 오른쪽 텍스트 패널 형식):

```
### Style
Baroque (0.82)

### Subject
virgin_mary (0.71)
Mother of Christ; often in a blue mantle, sometimes crowned as Queen of Heaven

Top-3:
- virgin_mary: 0.71
- madonna_child: 0.44
- john_baptist: 0.12

### Objects
1. halo
  halo는 신성·성인을 나타내는 강한 단서 기호다
2. lily
  순결을 상징하며 성모 마리아와 자주 함께 등장한다
- angel (설명 없음)
```

왼쪽에는 탐지된 사물(halo, lily, angel 등)의 bbox가 원본 이미지 위에 그려진다. 주제 확신도가
낮으면("모름" 기준 τ_subject=0.65 미만) `No iconographic subject identified`로 솔직하게 답한다
(§1.4 Abstention). 실제 평가 수치는 `md/progress_report.md` §5 참고.

---

## 설치 및 실행 (수동 — demo.ipynb 없이 돌릴 경우)

```bash
git clone https://github.com/cac66/2026CVPROJECT_Iconography_model.git
cd 2026CVPROJECT_Iconography_model
git lfs install && git lfs pull
pip install -r requirements.txt

export CV_ART_DATA_ROOT="$(pwd)/iconography_model/data"   # repo에 들어있는 deart_classes.json을 쓰게

# 전체 파이프라인 추론 (이미지 한 장 → style/subject/객체 + 시각화 PNG)
python iconography_model/src/pipeline.py --image path/to/example.jpg
```

`detector`/`classifier` 가중치는 이미 repo에 포함돼 있어서(아래 "모델 가중치") 바로 동작한다.

---

## 프로젝트 구조

```
├── md/                                       # 설계 계획서 + 결과 보고서
│   ├── iconography_model_plan.md             # 모델 설계 계획서
│   ├── iconography_data_preprocessing_plan.md  # 데이터 전처리 계획서
│   └── progress_report.md                    # 데이터·사전·학습·평가 결과 보고서
│
├── demo.ipynb                     # Colab 데모 노트북 (위 배지로 바로 열림)
│
├── style_model/                   # 화풍 분류 모델 (ConvNeXt-tiny multistage, frozen)
│   ├── data/                      # best_model_fp32.pth(Git LFS), meta.json, temperature.json
│   └── style_infer.py             # 추론 스크립트/모듈 (StyleModel 클래스)
│
└── iconography_model/
    ├── dataset/
    │   ├── ArtInsight_iconography_dictionary_EN.xlsx  # Iconography/Subject 사전
    │   └── mappings/                                   # C2~C5 매핑 표
    ├── notebooks/            # 01_collect → 02_label_dedup → 03_report (데이터 수집·전처리 기록)
    ├── data/T1_deart/deart_classes.json   # Detector 70-class 이름 순서 (추론용 최소 파일)
    ├── runs/                 # 학습된 가중치 (Git LFS) — 아래 "모델 가중치" 참고
    └── src/
        ├── config.py                   # 공통 경로·threshold 설정
        ├── dictionary.py               # 사전/매핑 조회 (정확 일치)
        ├── detector/
        │   ├── train_yolo.py           # YOLO11m DEArt 70-class fine-tune
        │   ├── infer_yolo.py           # 추론 + bbox 시각화
        │   ├── precompute_object_scores.py  # subject classifier 입력용 객체 max score 추출
        │   └── grounding_dino.py       # 보조 zero-shot detector
        ├── subject_classifier/
        │   ├── embed.py                # SigLIP(frozen) embedding 추출
        │   ├── model.py, losses.py     # MLP head, Asymmetric Loss
        │   ├── dataset.py, train.py    # 학습 (masked loss, tau_subject 탐색)
        │   └── infer.py                # 추론 + top-3 시각화
        ├── eval/evaluate.py            # Detector mAP · Subject classifier mAP/top-k · abstention 평가
        └── pipeline.py                 # style + detector + classifier + 사전 → 최종 출력 (demo.ipynb가 직접 호출)
```

---

## 데이터 접근 / 준비 / split

### 원본 데이터 출처 (전부 공개 데이터셋, 연구용)
| 이름 | 용도 | 출처 |
|---|---|---|
| DEArt | Detector 학습(T1) | Zenodo [10.5281/zenodo.6984525](https://zenodo.org/records/6984525) |
| Iconclass AI Test Set | Subject classifier 학습(T2) | HuggingFace [`biglam/brill_iconclass`](https://huggingface.co/datasets/biglam/brill_iconclass) |
| ArtDL | Subject classifier 학습(T3) | Zenodo [10.5281/zenodo.6473001](https://zenodo.org/records/6473001) |
| IconArt | 평가(E1) | Zenodo [10.5281/zenodo.4737063](https://zenodo.org/records/4737063) |
| SemArt | 평가(E3, E5) | Aston Data Explorer [eprint 380](https://researchdata.aston.ac.uk/id/eprint/380/) |
| WikiArt | Abstention 평가(E6) 일부 | 화풍 모델 학습에 쓰인 것과 동일 — 이 repo는 이미지를 재배포하지 않음(아래 참고) |

### 이 repo에 포함된 것 / 안 된 것
- **학습용 원본 이미지(T1/T2/T3의 train·val 전체 풀)는 포함하지 않는다** — 용량(수 GB~수십 GB) 때문. 재학습은 지원하지 않는다.
- **평가·데모 재현에 필요한 최소 데이터(`eval_data.zip`)는 Release에 올려 둔다**: T1/T2/T3는 **test split만**, E1/E3/E5는 평가 전용이라 전체, E6는 manifest만(이미지는 E1/E3를 참조 — WikiArt 쪽 행은 이미지 없음, 팀이 보유한 WikiArt 원본이 따로 필요).
- 전처리(리사이즈, 라벨 매칭, 도메인 필터, 중복 제거, split, 화풍 예측 등) 방법은 `md/iconography_data_preprocessing_plan.md`(계획)과 `md/progress_report.md` §2(실제 결과)에 단계별로 정리돼 있다.
- **Train/Val/Test split**: 대표 subject(또는 negative)를 기준으로 80:20으로 나눈 뒤, 그 20%를 다시 50:50(val/test)으로 나누는 2단계 stratified split (T1은 공식 split이 없어 bbox class 기준으로 근사). 자세한 내용은 `md/progress_report.md` §2.1.

### 모델 가중치 (Git LFS)
- `iconography_model/runs/detector/weights/best.pt` — YOLO11m Detector
- `iconography_model/runs/subject_classifier/best_classifier.pt` — Subject classifier
- `style_model/data/best_model_fp32.pth` — 화풍 분류 모델

`git clone` 후 `git lfs pull`을 한 번 해야 실제 가중치 파일이 받아진다(`demo.ipynb` 1번 셀에 포함됨).

---

## 평가 재현

`iconography_model/src/eval/evaluate.py`가 다음을 계산한다 (자세한 수치·해석은 `md/progress_report.md` §5):

| 평가 대상 | 지표 | 데이터 |
|---|---|---|
| Detector | mAP@0.5, mAP@0.5:0.95, class별 AP | T1(DEArt) test |
| Subject classifier | mAP, top-1/top-3 정확도 | T2(Iconclass) test, T3(ArtDL) test, E5(SemArt 제목 매칭) |
| Abstention | STYLE_ONLY precision/recall | E6 |

이 repo의 **Releases**에서 `eval_data.zip`을 받아 압축을 푼 뒤, 데이터셋별 폴더 안의
`embeddings/`·`object_scores/`를 공용 폴더로 모으고 환경변수를 맞춰 실행한다:

```bash
mkdir -p eval_data/_embed_all eval_data/_obj_all
cp eval_data/*/embeddings/*.npy eval_data/_embed_all/
cp eval_data/*/object_scores/*.npy eval_data/_obj_all/

export CV_ART_DATA_ROOT="$(pwd)/eval_data"
export CV_ART_EMBED_DIR="$(pwd)/eval_data/_embed_all"
export CV_ART_OBJ_DIR="$(pwd)/eval_data/_obj_all"
python iconography_model/src/eval/evaluate.py
```

결과는 `iconography_model/runs/eval/eval_<시각>.json`에 저장된다.

범위 밖으로 둔 평가 항목(baseline 비교, ablation, E3 gold 기반 end-to-end 등)은
`md/progress_report.md` §6에 명시했다.

---

## 알려진 한계

사전-Detector 어휘 불일치, E1 수량 부족, E3 gold annotation 미수행 등 — 전체 목록과 각각의 이유는
`md/progress_report.md` §6("범위와 알려진 한계")에 정리돼 있다.
