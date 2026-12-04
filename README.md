# ArtInsight 도상학(Iconography) 모델

그림(이미지) 한 장을 입력하면 **화풍(style)**, **종교적/신화적/역사적 주제(subject)**, **그 주제를 암시하는
사물**을 찾아내고, 사람이 미리 검증해 둔 사전에서 설명을 그대로 꺼내 보여주는 모델이다.

---

## 실행 환경

- Python 3.10 이상
- GPU 권장(없어도 CPU로 동작하지만 느림). 추론에 쓰는 모델(SigLIP base, YOLO11m, ConvNeXt-tiny 화풍 모델,
  작은 MLP classifier)은 전부 가볍고 1장씩 forward pass만 하므로, Colab 무료 T4로도 충분함.
- 재학습은 지원하지 않음 — 학습된 가중치로 **추론·평가 재현만** 함.

---

## 빠른 시작 (Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cac66/CV_iconography_model/blob/cd157e8/demo.ipynb)

1. 위 배지를 클릭해 `demo.ipynb`를 Colab에서 연다.
2. 상단 메뉴 **런타임 → 런타임 유형 변경 → GPU**로 바꾼다.
3. 셀을 **위에서부터 순서대로** 실행한다.
   - 1~3: 저장소 clone(코드 + 가중치, Git LFS) + 라이브러리 설치 + 파이프라인 로드.
   - 4: 이미지를 업로드하면 bbox + 화풍/주제 top-3/사물 설명을 셀 출력에 바로 보여줌.
   - 5: 공개된 평가 데이터로 mAP/top-k/abstention 지표를 재현함.

---

## 설치 및 실행 (수동 — demo.ipynb 없이 터미널에서 돌릴 경우)

```bash
git clone https://github.com/cac66/CV_iconography_model.git
cd CV_iconography_model
git lfs install && git lfs pull      # 모델 가중치(.pt/.pth)를 실제로 받음
pip install -r requirements.txt

export CV_ART_DATA_ROOT="$(pwd)/iconography_model/data"

# 전체 파이프라인 추론 (이미지 한 장 → style/subject/객체 + 시각화 PNG)
python iconography_model/src/pipeline.py --image path/to/example.jpg
```

가중치는 이미 저장소에 포함돼 있어서(Git LFS) `git lfs pull`만 하면 바로 추론이 된다.

---

## 데이터 / 사전학습 모델 준비

### 모델 가중치 (Git LFS — 저장소에 이미 포함)
- `iconography_model/runs/detector/weights/best.pt` — YOLO11m Detector
- `iconography_model/runs/subject_classifier/best_classifier.pt` — Subject classifier
- `style_model/data/best_model_fp32.pth` — 화풍 분류 모델

`git clone` 후 `git lfs pull`을 한 번 해야 실제 가중치 파일이 받아진다(`demo.ipynb` 1번 셀에 포함됨).
별도로 내려받거나 재학습할 필요는 없다.

### 평가 데이터 (`eval_data.zip` — 저장소 Release에서 별도 다운로드)
학습용 원본 이미지 전체는 용량(수 GB~수십 GB)과 각 데이터셋의 라이선스 때문에 이 저장소에 포함하지
않는다. 평가·데모 재현에 필요한 최소 데이터만 **Release**에 올려 둔다:

```bash
curl -s https://api.github.com/repos/cac66/CV_iconography_model/releases/latest \
  | grep "browser_download_url.*eval_data.zip" | cut -d '"' -f 4 \
  | xargs -n 1 wget -O eval_data.zip
unzip eval_data.zip -d eval_data
```

구성: T1/T2/T3는 **test split만**, E1/E3/E5는 평가 전용이라 전체, E6는 manifest만 포함(이미지는
E1/E3를 참조 — WikiArt 쪽 행은 이미지가 없어 평가에서 자동으로 건너뜀).

### 원본 데이터 출처 (재배포 제한 — 필요 시 각자 받아야 함)

이 저장소는 아래 데이터셋의 **원본 이미지를 재배포하지 않는다.** 각 데이터셋은 자체 라이선스/이용
조건을 가지므로, 재학습이나 추가 실험이 필요하면 아래 공식 출처에서 직접 받아 각 데이터셋의 이용
조건을 따라야 한다.

| 이름 | 용도 | 출처 |
|---|---|---|
| DEArt | Detector 학습(T1) | Zenodo [10.5281/zenodo.6984525](https://zenodo.org/records/6984525) |
| Iconclass AI Test Set | Subject classifier 학습(T2) | HuggingFace [`biglam/brill_iconclass`](https://huggingface.co/datasets/biglam/brill_iconclass) |
| ArtDL | Subject classifier 학습(T3) | Zenodo [10.5281/zenodo.6473001](https://zenodo.org/records/6473001) |
| IconArt | 평가(E1) | Zenodo [10.5281/zenodo.4737063](https://zenodo.org/records/4737063) |
| SemArt | 평가(E3, E5) | Aston Data Explorer [eprint 380](https://researchdata.aston.ac.uk/id/eprint/380/) |
| WikiArt | Abstention 평가(E6) 일부 | 화풍 모델 학습에 쓰인 것과 동일 — 이미지 재배포하지 않음 |

---

## 프로젝트 구조

```
├── demo.ipynb                     # Colab 데모 노트북 (실행 + 평가 재현)
│
├── style_model/                   # 화풍 분류 모델 (ConvNeXt-tiny multistage, frozen)
│   ├── data/                      # best_model_fp32.pth(Git LFS), meta.json, temperature.json
│   └── style_infer.py             # 추론 스크립트/모듈 (StyleModel 클래스)
│
└── iconography_model/
    ├── dataset/
    │   ├── ArtInsight_iconography_dictionary_EN.xlsx  # Iconography/Subject 사전
    │   └── mappings/                                   # C2~C3 매핑 표
    ├── data/T1_deart/deart_classes.json   # Detector 70-class 이름 순서 (추론용 최소 파일)
    ├── runs/                 # 학습된 가중치 (Git LFS)
    └── src/
        ├── config.py                        # 공통 경로·threshold 설정
        ├── dictionary.py                     # 사전/매핑 조회 (정확 일치)
        ├── pipeline.py                       # style + detector + classifier + 사전 → 최종 출력
        ├── detector/
        │   ├── train_yolo.py                 # YOLO11m DEArt 70-class fine-tune
        │   ├── infer_yolo.py                 # 추론 + bbox 시각화
        │   ├── precompute_object_scores.py   # subject classifier 입력용 객체 max score 추출
        │   └── grounding_dino.py             # 보조 zero-shot detector
        ├── subject_classifier/
        │   ├── embed.py                       # SigLIP(frozen) embedding 추출
        │   ├── model.py                        # MLP head
        │   ├── dataset.py                      # masked loss용 Dataset
        │   └── infer.py                        # 추론 + top-3 시각화
        └── eval/
            ├── evaluate.py                     # Detector mAP · Subject classifier mAP/top-k · abstention 평가
            ├── compare_runs.py                 # 두 평가 결과(json) 비교
            ├── run_pipeline_on_manifest.py      # manifest 전체에 파이프라인 돌려 이미지별 결과 CSV로 저장
            └── tune_tau_subject.py              # abstain 임계값 재탐색
```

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
낮으면 `No iconographic subject identified`로 답한다.

<!-- TODO: 실행 결과 스크린샷 첨부 -->

---

## 평가 재현

`iconography_model/src/eval/evaluate.py`가 다음을 계산한다:

| 평가 대상 | 지표 | 데이터 |
|---|---|---|
| Detector | mAP@0.5, mAP@0.5:0.95, class별 AP | T1(DEArt) test |
| Subject classifier | mAP, top-1/top-3 정확도 | T2(Iconclass) test, T3(ArtDL) test, E5(SemArt 제목 매칭) |
| Abstention | STYLE_ONLY precision/recall | E6 |

위 "데이터 / 사전학습 모델 준비"에서 받은 `eval_data.zip`을 압축 푼 뒤, 데이터셋별 폴더 안의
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

결과는 `iconography_model/runs/eval/eval_<태그>_<시각>.json`에 저장된다. 두 결과를 비교하려면:

```bash
python iconography_model/src/eval/compare_runs.py --before <전>.json --after <후>.json
```
