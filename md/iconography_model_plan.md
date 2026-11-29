# ArtInsight 도상학 모델 계획서

## 1. 목표

작품 이미지 한 장과 화풍 모델의 출력을 받아, **도상학적으로 의미 있는 객체의 위치·의미**와 **작품의 주제(subject)**를 웹페이지로 보여준다.

- 해설 문장을 생성하지 않는다. 모든 설명 텍스트는 직접 만든 사전에서 가져온다.
- 도상학적 요소가 없는 작품은 "요소 없음(abstention)"을 정식 출력으로 낸다.
- 실행 환경은 무료 Google Colab T4 GPU(16GB)이고, 모델이 쓰는 언어는 모두 영어다.

## 2. 시스템 구조

```
입력: 이미지 + style JSON
        │
        ├─► [Detector] YOLO11m (DEArt 70 class) ───────────► 객체 bbox + class + score
        │        └─ 보조: Grounding DINO zero-shot
        │             (① subject별 DEArt 밖 객체  ② YOLO 탐지 결과 없음 → 일반 어휘)
        │
        ├─► [Image encoder] SigLIP ViT-B/16 (frozen) ──► image embedding (768-d)
        │
        └─► style vector (top-1 one-hot × prob 22-d + uncertain flag)
                         │
                         ▼
        [Subject classifier] MLP (multi-label, sigmoid)
          입력 = image embedding ⊕ style vector ⊕ 객체 score vector (70-d)
          출력 = 72 subject (모두 τ_subject 미만이면 abstention)
                         │
                         ▼
        [사전 조회] Subject_Dictionary / Iconography_Dictionary (정확 일치)
                         │
                         ▼
        출력: 웹페이지 (bbox 이미지 + Style + subject + 객체별 설명)
```

## 3. 입력

이미지 파일과, 화풍 모델 출력 중 **top-1만** 받는다.

```json
{
  "file": "high renaissance.jpeg",
  "top1": {
    "rank": 1,
    "style": "High Renaissance",
    "prob": 0.9797
  }
}
```

- **Style 벡터**: `top1.style`의 one-hot(22-d)에 `top1.prob`를 곱한다. 예: High Renaissance 자리만 0.9797이고 나머지는 0이다.
- **Style 불확실 처리**: `top1.prob`가 **τ_style = 0.35** 미만이면 `"style": "uncertain"`으로 바꾼다. 이때 classifier에는 style 벡터를 0으로, uncertain flag를 1로 넣는다. 22개 class 밖의 화풍(Gothic, 동양화 등)도 이 경로로 처리된다.

## 4. 출력 (웹페이지)

| 왼쪽 | 오른쪽 |
|---|---|
| 원본 이미지 위에 **표시 대상 객체만** bbox와 번호를 그린다 | ① **Style**: label + confidence (또는 `uncertain`) |
| | ② **Subject**: top-1 subject + score, top-3 후보, 사전 설명 |
| | ③ **객체 목록**: 번호, 이름, 의미, 주의 문구 |

### 출력 모드 (`caption_mode`)

- `STYLE_AND_ICONOGRAPHY`: subject가 확인되었거나, 강한 단서 객체가 있을 때 쓴다.
- `STYLE_ONLY` (abstention): 모든 subject score가 τ_subject 미만이고, 강한 단서 객체도 없을 때 쓴다. 이때 화면에는 "No iconographic subject identified"를 표시한다.

### 객체 표시 규칙

모든 탐지 객체를 보여주지 않고, 아래 조건을 만족하는 객체만 표시한다.

1. 예측 subject의 `Visual cues (DEArt classes)`에 포함된 객체를 표시한다.
2. Output category가 `Strong symbol candidate` 또는 `Subject identifier`인 객체는 subject가 없어도 표시한다.
3. 보조 detector가 찾은 객체 중 사전 조회 결과가 있는 객체를 표시한다.
4. 그 외(`Contextual interpretation`, `Subject / context` 등)는 기본적으로 숨긴다.
5. **객체 목록이 비지 않게 한다.** 1–4를 거친 뒤에도 목록이 비어 있으면, 탐지된 객체(YOLO와 보조 detector 결과)를 score 상위 5개까지 **설명 없이 이름만** 표시한다.

### 설명 행 선택 규칙

같은 객체에 행이 여러 개 있으면(예: dove 4행) 다음 순서로 하나를 고른다.

1. `Linked Iconclass codes`에 예측 subject 코드가 있는 행
2. `Period / Movement`가 style과 맞는 행
3. 둘 다 없으면 설명 없이 이름만 표시한다.

## 5. 데이터

| 데이터 | 용도 | 규모 | License |
|---|---|---|---|
| **DEArt** | Detector 학습·평가 | 15k장, 70 class bbox (12–18세기 회화) | 공개 데이터 |
| **Iconclass AI Test Set** | Subject classifier 학습 | 87k장 중 회화 위주로 필터링 | CC0 |
| **ArtDL** | Subject classifier 학습 (성인 10 class, 회화 전용) | 42k장 | CC BY 4.0, 학술용 |
| **WikiArt** (화풍 모델 데이터) | Abstention **평가 전용** (근현대 작품) | 약 500장 | 화풍 모델과 동일 |
| **ArtInsight 사전 v2** | 설명 텍스트, class–subject 연결 | 객체 91행, subject 72개 | 자체 제작 |

### Subject label 생성
- **Iconclass**: 이미지의 코드에서 qualifier(`(+…)`)를 지운 뒤, `Subject_Dictionary` 코드로 **prefix 매칭**해 multi-label을 만든다. 예: `11H(PETER)1` → `peter`.
- **ArtDL**: `11F(MARY)`를 `11F`로 바꾸고 나머지 9개 class는 그대로 매칭한다. ArtDL 이미지는 **10개 class에만 loss를 계산**한다(masked loss). 나머지 62개 subject는 annotation이 없어서, 0으로 두면 잘못된 negative가 되기 때문이다.
- **Negative (all-zero label)**: Iconclass 이미지 중 72개 subject에 하나도 매칭되지 않는 풍경(`25H`), 초상(`61B`), 정물(`41E`) 등을 쓴다. 별도의 `none` class 없이, 모든 subject score를 낮추는 방향으로 학습된다.
- 72개 중 학습 샘플이 20장 미만인 subject는 상위 코드로 합치거나 평가에서 제외한다.

### 전처리
- **Domain 필터**: 판화·드로잉·필사본 비중을 낮추기 위해 채도 heuristic과 CLIP zero-shot("painting" vs "engraving")을 함께 쓴다.
- **중복 제거**: pHash로 near-duplicate를 지운 뒤 split한다.
- **Split**: DEArt와 ArtDL은 공식 split을 따르고, Iconclass는 최상위 division 기준 stratified 80/10/10으로 나눈다.

## 6. 모델

### 6.1 Detector
- **주력**: Ultralytics **YOLO11m**을 DEArt 70개 class로 fine-tune한다.
- **보조**: **Grounding DINO (tiny)** zero-shot. 아래 두 경우에만 실행한다.

| 실행 조건 | Prompt | 결과 처리 |
|---|---|---|
| ① 예측 subject에 DEArt 밖 단서가 있을 때 | subject별 prompt 표의 객체 (예: `vanitas` → hourglass, candle, soap bubble / `justice` → scales) | 사전 조회 결과(설명)와 함께 표시한다 |
| ② YOLO 탐지 결과가 없을 때 (score ≥ 0.25인 box가 0개) | **일반 어휘 목록**: 사전의 DEArt 밖 객체 전체 + 회화에 흔한 일반 객체 (person, tree, house, flower, fruit, vase, table, chair, animal 등) | 사전에 대입해 설명이 있으면 설명을, 없으면 객체 이름만 표시한다 |

- **사전 대입 방식**: prompt 단어를 사전의 `Object key`(밑줄을 공백으로 바꾼 형태)와 똑같이 쓴다. 탐지된 label이 그대로 사전 key가 되므로 정확 일치로 조회된다. 사전에 없는 일반 객체는 조회 결과 없음으로 처리한다.
- 일반 어휘 목록은 Grounding DINO의 text token 한도에 맞춰 2–3개 묶음으로 나눠 추론한다.
- 보조 detector의 box score threshold는 0.35로 둔다.

### 6.2 Subject classifier
- **Image encoder**: SigLIP ViT-B/16 (`google/siglip-base-patch16-224`)을 frozen으로 쓴다. Embedding은 미리 추출해 저장한다.
- **입력 벡터**: `[image embedding 768 ; style top-1 one-hot × prob 22 ; uncertain flag 1 ; 객체 max score 70]`
  - 객체 score는 학습 때도 **detector 예측값**을 넣어, 추론 시 입력 분포와 맞춘다.
  - Style은 학습 샘플마다 **화풍 모델 예측값**을 넣고, τ_style 규칙을 똑같이 적용한다.
- **Head**: MLP (hidden 512, dropout 0.3) → 72 sigmoid
- **Loss**: Asymmetric Loss (class 불균형 대응)
- **τ_subject**: validation set에서 F1이 최대가 되는 값으로 정한다.

### 6.3 사전
- `Iconography_Dictionary`: key는 `DEArt class`다. 설명은 의미, 주의 문구, output category로 구성된다.
- `Subject_Dictionary`: key는 `Iconclass code`다. Visual cue(DEArt class), decisive cue, Iconclass 공식 텍스트가 들어 있다.
- 조회는 모두 **정확 일치**로 한다. 자유 텍스트 매칭은 쓰지 않는다.

## 7. 학습 설정 (T4)

| 항목 | Detector (YOLO11m) | Subject classifier |
|---|---|---|
| 입력 크기 | 640 | 224 (SigLIP), 객체 score는 640 |
| Batch / Epoch | 16 / 100 (early stopping) | 256 / 50 |
| 정밀도 | AMP (fp16) | fp32 (head만 학습) |
| 예상 시간 | 수 시간 (세션 분할) | Embedding 추출 1회 + 학습 수 분 |
| 저장 | epoch마다 Google Drive에 checkpoint를 저장한다 | 동일 |

## 8. 평가

| 대상 | 지표 | 데이터 |
|---|---|---|
| Detector | mAP@0.5, class별 AP | DEArt test |
| 보조 detector | Image-level recall, 근현대 작품 오탐률 | Iconclass test (객체 코드), IconArt `ruins` bbox |
| 객체 목록 fallback | 객체 목록이 비지 않은 비율, 표시 객체 중 설명이 붙은 비율 | WikiArt 근현대 (abstention 평가셋) |
| Subject classifier | mAP, top-1/top-3 accuracy | Iconclass test, ArtDL test, SemArt 제목 기반 회화 셋 (top-k 위주) |
| Abstention | `STYLE_ONLY` precision / recall | WikiArt 근현대 + 도상학 회화 혼합 셋 |
| Ablation | 입력 구성별 subject mAP 비교 | (image) / (+style) / (+객체 score) / (전체) |
| End-to-end | subject·객체·의미 일치도 | IconArt test, SemArt gold annotation 200장 |
| Baseline | 위 지표 동일 | Qwen2.5-VL-3B zero-shot, Grounding DINO zero-shot (DEArt test) |

## 9. 웹 구현

- **Gradio** (Colab에서 실행)로 만든다.
- 왼쪽은 `gr.AnnotatedImage`로 bbox를 표시하고, 오른쪽은 Style, Subject, 객체 목록을 Markdown 패널로 보여준다.
- 추론 결과는 `DB_Schema` 시트의 field 구조(JSON)로도 함께 저장한다.

## 10. 한계

- DEArt는 12–18세기 회화 기준이라 19세기 이후 작품에서는 detector 성능이 떨어진다.
- 근현대 작품은 대부분 `STYLE_ONLY`로 처리된다. 개인 상징(Surrealism 등)은 다루지 않는다.
- 사전의 의미·주의 문구는 초안이므로 최종 사용 전에 검토가 필요하다.
