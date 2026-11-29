# ArtInsight 도상학 모델 — 결과 보고 (2026-11-28)

> 근거 문서: `iconography_model_plan.md`(모델 설계), `iconography_data_preprocessing_plan.md`(데이터 계획), 그리고 실제 데이터 처리·학습·평가 결과(`02_label_dedup.ipynb`, `03_report.ipynb`, `src/eval/evaluate.py` 출력).

데이터 수집·전처리, Detector(YOLO11m)와 Subject classifier 학습, 평가까지 전 과정이 끝났다. 이 문서는 처음 보는 사람도 "무엇을 만들었고, 데이터와 성능이 어떤 상태인지" 파악할 수 있게 정리했다.

---

## 1. 모델이 하는 일과 전체 구조

### 1.1 한 줄 요약
그림(이미지) 한 장을 넣으면, **"이 그림이 어떤 화풍인지", "어떤 종교적/신화적/역사적 주제를 그린 건지", "그림 속 어떤 사물이 그 주제를 암시하는지"**를 찾아내서, 사람이 미리 써 둔 설명과 함께 웹페이지로 보여주는 프로그램이다. ChatGPT처럼 문장을 새로 만들어내는 게 아니라, 찾아낸 정보를 **미리 만들어 둔 사전(辭典)에서 그대로 꺼내 보여준다** — 이게 이 프로젝트의 가장 중요한 설계 원칙이다. AI가 지어낸 말이 아니라 사람이 검증한 설명만 나가게 하려는 의도다.

### 1.2 전체 흐름

```
입력: 그림 이미지 1장 + (다른 모델이 미리 알려준) 화풍 정보
        │
        ├─► ① Detector (YOLO11m)          → 그림 속 사물의 위치(bbox)와 종류, 확신도
        │        └─ 보조로만 ② Grounding DINO를 돌림
        │
        ├─► ③ SigLIP (이미지 인코더)        → 그림 전체를 숫자 벡터(768개 숫자)로 요약
        │
        └─► ④ 화풍 정보를 숫자 벡터로 변환
                         │
                         ▼
        ⑤ Subject classifier (주제 분류기)
           위 세 가지(③+④+①)를 다 이어붙여서 입력으로 받고,
           "이 그림의 주제가 무엇일 확률이 72가지 주제 중 각각 몇 %인가"를 계산
                         │
                         ▼
        ⑥ 사전 조회 — 찾아낸 주제·사물 이름으로 미리 만든 사전을 찾아본다 (정확히 일치하는 것만)
                         │
                         ▼
        ⑦ 웹페이지 출력 — 그림 위에 사물 표시 + 옆에 화풍/주제/사물 설명 글
```

### 1.3 각 부품이 왜 필요한가

- **① Detector (YOLO11m)** — "이 그림 안에 책, 해골, 십자가, 칼 같은 게 어디에 있는지" 직접 찾아내는 부품이다. DEArt라는, 12~18세기 회화에 사람이 직접 박스를 그려 "이게 책이다", "이게 칼이다"라고 표시해 둔 데이터로 이 부품을 학습시켰다. 70종류의 사물을 구분하도록 훈련했다.
- **② Grounding DINO (보조 탐지기)** — YOLO는 70종류만 알기 때문에, 그 밖의 사물(예: 모래시계, 저울처럼 특정 주제에만 나오는 단서)이 필요하거나, YOLO가 그림에서 아무것도 못 찾았을 때만 추가로 불러서 쓴다. 미리 학습시키지 않고 "이 단어들을 찾아봐"라고 즉석에서 지시하는 방식(zero-shot)이라, 비용이 크기 때문에 꼭 필요할 때만 쓴다.
- **③ SigLIP (이미지 인코더)** — 그림 전체의 "느낌"을 숫자로 압축하는 부품이다. 이미 다른 데이터로 잘 학습된 기성 모델을 그대로 가져다 쓰고(추가 학습하지 않음, "frozen"), 계산 비용을 아끼기 위해 미리 한 번 돌려서 결과를 저장해 둔다.
- **④ 화풍 정보** — 이 프로젝트의 또 다른 모델(화풍 분류 모델)이 미리 "이 그림은 90% 확률로 바로크 양식"이라고 알려준 값을 그대로 받아서 쓴다. 화풍 모델이 자신 없어하면(확률 0.35 미만) "모르겠음"으로 처리해서, 억지로 틀린 화풍 정보를 주제 판단에 섞지 않게 한다.
- **⑤ Subject classifier (주제 분류기)** — ①③④에서 나온 정보를 전부 이어붙여, "72개 주제 중 이 그림에 해당하는 게 어느 것인가"를 판단하는 핵심 부품이다. 한 그림에 주제가 여러 개 겹칠 수 있어서(예: "성모"+"아기 예수") 다중 라벨 방식으로 학습했다.
- **⑥ 사전 조회** — AI가 찾아낸 "주제 이름"이나 "사물 이름"을 가지고, 사람이 미리 작성한 설명 사전을 글자 그대로 찾아본다. 사전에 없는 건 그냥 이름만 보여주고 설명은 안 붙인다 — 틀린 설명을 지어내지 않기 위한 장치다.

### 1.4 "모른다"고 솔직하게 답하는 기능 (Abstention)

이 모델은 도상학적 주제가 전혀 없는 그림(예: 추상화, 현대 작품)을 만나면 억지로 아무 주제나 갖다 붙이지 않고 **"도상학적 주제를 찾지 못했습니다"**라고 솔직하게 답하도록 설계했다. 이를 위해 따로 "주제 없음" 클래스를 만드는 대신, 풍경화·초상화·정물화처럼 애초에 종교/신화 주제가 없는 그림들을 "전부 0%"로 답해야 하는 학습 샘플로 섞어 넣었다. 모든 주제의 확률이 기준치(τ_subject)보다 낮으면 이 "모름" 모드로 넘어간다.

### 1.5 학습 시 특별히 신경 쓴 점
- **ArtDL 데이터는 10개 주제만 보고 나머지는 평가에서 뺀다(masked loss)** — ArtDL이라는 데이터셋은 성인(saint) 10명에 대해서만 라벨이 붙어 있다. 나머지 62개 주제에 대해 "이 그림엔 해당 안 됨(0%)"이라고 학습시키면, 사실은 맞을 수도 있는데 틀린 정답으로 억지로 가르치는 꼴이 된다. 그래서 그 62개 주제는 이 데이터로는 아예 채점하지 않는다.
- **학습과 실제 사용 환경을 똑같이 맞춘다** — 주제 분류기를 학습시킬 때도 "진짜 Detector가 내놓은 예측값"을 넣는다. 정답 라벨(사람이 그린 박스)을 대신 넣으면, 실전에서 Detector가 가끔 틀리는 상황과 안 맞아서 성능이 떨어지기 때문이다.

---

## 2. 데이터

Detector와 Subject classifier를 학습·평가하려면 성격이 다른 데이터셋 여러 개가 필요하다. T1~T3는 학습용, E1·E3·E5·E6는 평가 전용이다.

| ID | 데이터셋 | 역할 | 최종 규모 | 비고 |
|---|---|---|---|---|
| T1 | **DEArt** | Detector 학습 (70종류 사물 bbox) | 14,931장 (train 12,152 / val 1,519 / test 1,519) | 사물이 하나도 없는 배경 이미지 37장 포함 |
| T2 | **Iconclass AI Test Set** | Subject classifier 학습 (긍정 예시 + "주제 없음" 부정 예시) | 9,412장 (train 7,550 / val 944 / test 944) | 긍정 6,714 / 부정(negative) 2,698. 서버 로컬 디스크에서 직접 수집·가공(`src/data_prep/collect_t2_server.py`) |
| T3 | **ArtDL** | Subject classifier 학습 (성인 10명, masked loss) | 19,754장 (train 11,450 / val 4,144 / test 4,160) | class당 train은 최대 1,500장까지만 사용 |
| E1 | **IconArt** | Detector·전체 파이프라인 평가 | 1,480장, 박스 있는 857장에 총 3,009개 박스 | |
| E3 | **SemArt** 일부 | 사전 설명 품질 평가(이번 범위에서는 사람 검증 없이 매니페스트만) | 293장 (gold 후보 160 / 여유분 93 / 화풍-only 40) | |
| E5 | **SemArt** train/val, 제목 매칭 | Subject classifier 평가(회화 전용) | 2,209장 | 제목 기반 라벨이라 완전하지 않음 — top-k 지표 위주로 참고 |
| E6 | **WikiArt** 일부 + E1/E3 혼합 | Abstention 평가 | 2,773장 (주제 없음 1,040 / 주제+화풍 혼합 1,733) | WikiArt 쪽 이미지는 팀 보유 파일 필요(이 서버엔 없음) |

**중복 제거**: 평가용 데이터와 학습용 데이터에 같은 그림이 둘 다 있으면 공정한 평가가 안 되므로, 이미지를 지문처럼 비교(pHash, Hamming distance ≤ 8)해서 겹치는 걸 찾아 **학습용 쪽에서** 지웠다. 총 292쌍이 발견되어 T1에서 259장, T2에서 26장을 지웠다(T3는 겹치는 게 없었음).

**화풍(style) 참고 수치**: 화풍 모델은 20가지 화풍을 구분한다. 이번 데이터(T2/T3/E1/E3)에 돌려본 결과 화풍 확신도 0.35 미만("모름")으로 처리된 비율이 71.0%였다 — DEArt/ArtDL/Iconclass는 바로크·르네상스 같은 옛 화풍이 대부분인데, 화풍 모델은 근현대 화풍(추상표현주의, 입체파 등) 위주로 학습돼 있어서 두 데이터의 화풍 범위가 서로 크게 겹치지 않기 때문이다.

### 2.1 전처리 단계별 상세 — 무엇을 어떻게, 왜 했는가

`01_collect_*.ipynb`가 각 데이터셋을 받아와 긴 변 640px JPEG(quality 90)로 리사이즈해 `manifest_raw.csv`를 만들고 나면, `02_label_dedup.ipynb`(T2는 서버에서 따로 도는 `collect_t2_server.py`)가 아래 순서로 가공한다. 각 단계는 `iconography_data_preprocessing_plan.md` §4에서 정한 방법을 그대로 구현한 것이다.

1. **이미지 포맷/크기 통일** (모든 셋 공통) — 원본 해상도·포맷이 데이터셋마다 다 달라서, 학습 파이프라인이 같은 방식으로 다룰 수 있게 긴 변 640px·JPEG quality 90으로 맞춘다.
2. **라벨 매칭 (T2)** — Iconclass 코드(`raw_codes`)를 매핑표(`c2a_iconclass_to_subject.csv`)로 72개 `subject_id` 중 하나로 변환한다. 매핑되는 코드가 없는 이미지는 "주제 없음"(negative)으로 남겨 함께 학습셋에 포함한다 — abstention 기능을 학습시키려면 "진짜로 주제가 없는" 예시가 필요하기 때문이다.
3. **회화 도메인 필터 (T2)** — Iconclass AI Test Set에는 필사본 삽화·판화·흑백 스캔처럼 '회화가 아닌' 이미지가 섞여 있어서, (a) 채도(saturation) 하위 10% 컷과 (b) CLIP zero-shot "이게 회화인가" 분류를 함께 적용해 걸러낸다. 이미지 읽기에 실패한 행은 "모름"으로 통과시켜(탈락시키지 않음) 억울하게 걸러지지 않게 한다.
4. **subject당 cap (T2)** — 한 subject에 이미지가 몰리면 그 subject로 모델이 치우치므로, positive 이미지는 subject당 상한까지만 무작위로 남긴다.
5. **2단계 stratified split (T2, T1)** — 대표 subject(또는 negative/none)를 strat_key로 두고 80:20으로 먼저 나눈 뒤, 그 20%를 다시 50:50(val/test)으로 나눈다. 너무 적은 strat_key는 `'other'`로 합쳐서 stratify가 가능하게 한다. T1(DEArt)은 공식 split이 없어 "이미지당 가장 많이 등장하는 bbox class"를 strat_key로 근사해 같은 방식으로 나눈다.
6. **라벨 복원 + class별 cap (T3/ArtDL)** — 01에서 저장된 raw label을 dict로 복원해 실제 값이 1(참)인 class만 센다. `virgin_mary` 같은 특정 성인 class가 압도적으로 많아서, train split은 class당 최대 1,500장까지만 사용해 치우침을 줄인다.
7. **XML → YOLO 포맷 변환 (T1/DEArt)** — Pascal VOC류 XML의 bbox를 `resize_ratio`로 스케일링해 YOLO txt(`class_id cx cy w h`, 0~1 정규화)로 저장한다.
8. **VOC XML → COCO JSON 변환 (E1/IconArt)** — 평가 전용 데이터라 split 없이 전부 test로 둔다. `beard`/`capital`/`turban` 3개 class는 평가 대상에서 뺀다.
9. **type별 표본 추출 (E3/SemArt)** — religious/mythological/historical/still-life 중에서 160장 + 여유분 93장을, portrait/landscape 중에서 style-only 평가용 40장을 무작위로 뽑는다.
10. **pHash 기반 중복 제거 (공통)** — 평가셋(E1/E3/E5)과 학습셋(T1~T3)의 이미지를 지문처럼 비교해서, 겹치면 학습셋 쪽만 지운다. 평가 이미지가 학습에도 섞이면 평가가 무의미해지기 때문이다.
11. **화풍(style) 예측 미리 계산 (T2/T3/E1/E3)** — frozen 화풍 모델을 한 번 돌려 `style_top1`/`style_prob`를 manifest에 저장해 둔다. τ_style(0.35) 적용은 학습 코드 책임이라 여기서는 원본 확신도 값만 저장한다. T1(DEArt)은 object detection 전용이라 건너뛴다.
12. **최종 manifest 스키마 통일 (공통)** — 모든 셋을 `image_id/source/split/path/width/height/phash/subject_codes/subject_ids/label_mask/eval_tags/style_top1/style_prob/artist/title/year/source_id` 17개 컬럼으로 맞춘다.

---

## 3. 사전(Dictionary) — 제작 과정과 구성

"AI가 지어낸 설명이 아니라 사람이 검증한 설명만 보여준다"(§1.1)는 원칙을 실제로 지키는 건 이 사전(`ArtInsight_iconography_dictionary_EN.xlsx`)이다. 어떻게 만들어졌는지 정리한다.

### 3.1 출발점
팀원이 직접 만든 한국어 사전 초안을 바탕으로 했다. 초안은 4개 시트(도상 아이콘 사전 39행/고유 객체 약 35개, Style 연동 설계, DB 구조 권장, 읽기 전 주의)로 구성돼 있었고, 구조는 "객체 → 의미" 한 방향뿐이었다. 행마다 근거 URL이 달려 있었다.

### 3.2 v1 — 영어 번역
모델이 쓰는 언어를 영어로 통일하기로 하고 Claude가 번역했다. 한국어 셀 문자열을 영어 대응표로 바꾸는 방식으로, 서식과 열 구조는 그대로 두고 값만 교체했다. 번역되지 않은 한국어가 남아있으면 저장이 멈추도록 검사 로직을 넣어 누락을 방지했다.

### 3.3 v2 — 객체 사전 확장
기존 사전의 매칭률이 낮았던 원인을 진단했다 — **Detector(DEArt) 출력 어휘와 사전 key가 서로 거의 안 맞았다.** DEArt 70-class와 대조한 결과, 사전에 있는 객체 중 DEArt로 실제 탐지 가능한 건 9개뿐이었고, 반대로 DEArt의 도상학적 class 약 35개는 사전에 아예 없었다.

이를 보완해 `Iconography_Dictionary` 시트를 확장했다. 열 구성: `Period/Movement`, `Object key`, **`DEArt class`**(Detector class 이름과 직접 매칭), `Object (display name)`, `Possible meaning/context`, `Conditions & cautions`, `Output category`(강한 단서 여부 판정에 쓰임, `config.py`의 `STRONG_SYMBOL_CATEGORIES`), `Linked Iconclass codes`(이 객체가 어떤 subject의 단서인지).

같은 작업에서 **`Subject_Dictionary` 시트를 새로 추가**했다(원래 초안엔 없던 시트) — 72개 subject 각각에 `Description`, `Iconclass official text`, `Decisive cue`, `Visual cues (DEArt classes)` 등을 담아 "주제 자체"에 대한 설명도 조회할 수 있게 했다. `pipeline.py`의 주제 설명 표시와 `02_label_dedup.ipynb`의 E3 gold 검증 도구가 이 시트를 쓴다.

### 3.4 나머지 시트 수정
- `DB_Schema`: `source_url` 열을 지우고 `deart_class`, `subject_iconclass`, `subject_score` 필드를 추가했다.
- `Read_First`: URL 검증 문구를 "Iconclass 원문 기준 검증"으로 바꾸고, 새로 생긴 시트·열·category에 대한 설명을 추가했다.

### 3.5 한계
DEArt 70-class 중 사전과 실제로 연결된 건 9개뿐이고, 나머지 35개 class는 여전히 사전에 없다 — 그만큼 Detector가 찾아낸 사물 중 상당수는 지금도 "이름만 표시, 설명 없음"으로 남는다. 사전 항목의 근거 데이터(`mappings/c4_iicongraph_crosscheck.csv`)도 91개 객체만 다루고, 자동 키워드 매칭으로 후보를 추린 뒤 사람이 최종 확인한 것이라 전체 사전을 다 검증하지는 못했다. 이 불일치를 완전히 해소하려면 사전 쪽 객체를 더 늘리거나 DEArt class를 사전 기준으로 재정의해야 하는데, **시간 제약으로 이번 범위에서는 추가 보강 없이 현재 상태로 진행하기로 했다.**

---

## 4. 모델 학습

### 4.1 Detector (YOLO11m)
- **데이터**: T1(DEArt) train 12,152 / val 1,519, 긴 변 640px.
- **설정**: batch 16, epoch 최대 100 (early stopping patience 15), AMP(fp16), 사전학습 가중치(`yolo11m.pt`)에서 fine-tuning.
- **산출물**: `runs/detector/weights/best.pt`.

### 4.2 Subject classifier (MLP head)
- **입력 벡터(859차원)**: `[SigLIP image embedding 768 ; style top-1 one-hot×prob 20 ; uncertain flag 1 ; Detector 객체 max score 70]`.
- **데이터**: T2(Iconclass) + T3(ArtDL) train을 합쳐서 학습, 각각의 val로 검증.
- **설정**: hidden 512 / dropout 0.3, Asymmetric Loss(다중 라벨), batch 256, epoch 최대 50 (early stopping patience 8). ArtDL 샘플은 masked loss로 10개 주제만 채점.
- **τ_subject(모름 처리 기준값)**: validation macro-F1이 최대가 되는 지점으로 탐색한 결과 **0.65**.
- **산출물**: `runs/subject_classifier/best_classifier.pt`.

---

## 5. 평가 결과

### 5.1 Detector — T1(DEArt) test, 1,519장

| 지표 | 값 |
|---|---|
| mAP@0.5 | **0.507** |
| mAP@0.5:0.95 | **0.322** |

70개 class 중 잘 찾는 것(AP@0.5 기준)은 `zebra`(1.00), `centaur`(0.85), `crucifixion`(0.79), `halo`(0.79), `skull`(0.78), `person`(0.76) 등이고, 잘 못 찾는 것은 `fish`(0.00), `hands`(0.02), `lance`(0.14), `orange`(0.15), `sword`(0.20) 등이다. 사람 손처럼 형태가 일정하지 않고 작은 사물, 또는 학습 샘플이 적은 class에서 성능이 낮은 경향이 있다. class별 전체 수치는 `runs/eval/eval_*.json`에 있다.

### 5.2 Subject classifier

| 평가셋 | n (라벨 있는 행 기준) | mAP | top-1 정확도 | top-3 정확도 |
|---|---|---|---|---|
| T2(Iconclass) test | 667 / 942 | 0.368 | 0.496 | 0.664 |
| T3(ArtDL) test | 2,627 / 4,160 | 0.592 | 0.772 | 0.944 |
| E5(SemArt 제목 매칭) | 2,209 / 2,209 | 0.367 | 0.299 | 0.535 |

ArtDL(T3)이 가장 성능이 좋은 이유는 평가 대상이 10개 주제로 좁혀져 있고(masked), 학습 샘플도 가장 많기 때문이다. T2는 72개 주제 전체를 대상으로 하다 보니 상대적으로 어렵고, E5는 제목 기반의 노이즈 있는 라벨이라 가장 낮게 나왔다 — 셋 다 설계상 예상 가능한 결과다.

### 5.3 Abstention — E6, 2,273/2,773장 평가 (WikiArt 500장은 이미지 미보유로 제외)

| TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|
| 492 | 818 | 48 | 915 | **0.376** | **0.911** |

Recall이 매우 높아 실제로 "주제 없음"인 그림은 거의 다 걸러낸다. 반대로 Precision은 낮아서, 진짜 도상학적 주제가 있는 그림도 "모름"으로 과도하게 답하는 경우(FP 818건)가 많다. 이는 Subject classifier의 top-1 정확도가 50% 선인 것과 같은 원인으로 보인다 — 실제 주제가 있어도 확신도가 τ_subject(0.65)를 못 넘어 abstain으로 넘어가는 경우가 잦다는 뜻이다.

---

## 6. 범위와 알려진 한계

이번 프로젝트 범위에서 다루지 않거나 해결하지 못한 부분을 명시한다.

1. **E1(IconArt) 수량 부족** — 계획 2,977장 대비 1,480장만 확보됨. 원인 미파악, 재수집하지 않기로 함.
2. **T2_iconclass 폴더 용량 초과** — plan상 예산(셋당 2GB)을 넘어 4.42GB. 용량 축소 조치는 하지 않음.
3. **E3 gold annotation(사전 설명의 사람 검증)** — 도상학 주제를 직접 식별하는 전문성이 필요한 작업이라 이번 범위에서는 수행하지 않음. 사전(`ArtInsight_iconography_dictionary_EN.xlsx`)의 설명은 검증 없이 현재 버전을 그대로 사용.
4. **E6 평가 중 WikiArt 이미지 누락** — WikiArt 원본은 처음부터 이미지 파일을 따로 받지 않는 설계(ID만 보유)라, abstention 평가에서 해당 500장은 제외됨.
5. **Baseline 비교, ablation, End-to-end 의미 일치도 평가** — plan §8에 정의돼 있으나, 4번(E3 gold)에 의존하거나 범위를 벗어나 수행하지 않음.
6. **사전-Detector 어휘 불일치** — DEArt 70-class 중 사전과 실제로 연결된 건 9개뿐. 보강하지 않고 현재 상태로 진행함 (§3.5).
