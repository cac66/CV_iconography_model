# ArtInsight 도상학 모델 — 데이터 전처리 계획서

> 상위 문서: `iconography_model_plan.md`
> 환경: 무료 Google Colab (T4, Colab 로컬 디스크 약 100GB, Drive 15GB)
> 원칙: 가공이 끝난 데이터셋은 **각각 2GB 이하**로 만든다. 원본은 Colab 로컬 디스크에서만 처리하고 Drive에는 올리지 않는다.

---

## 0. 한눈에 보기

| ID | 데이터 | 역할 | 사용 규모 | 가공 후 크기 |
|---|---|---|---|---|
| T1 | DEArt | Detector 학습·평가 | 15k장 전체 | ≈ 1.5GB |
| T2 | Iconclass AI Test Set | Subject classifier 학습 (positive + negative) | 87k → 약 15k장 | ≈ 1.5GB |
| T3 | ArtDL | Subject classifier 학습 (성인 10 class) | 42k → 약 15k장 | ≈ 1.5GB |
| E1 | IconArt test | Detector·subject·end-to-end 평가 | 2,977장 (bbox 1,480장) | ≈ 0.3GB |
| E2 | ArtDL test | Subject 평가 (+ attribute bbox, 제공될 경우) | 공식 test split | T3에 포함 |
| E3 | SemArt test 일부 + Claude gold annotation | **도상학 설명 검증** | 약 400장 (gold 200장) | ≈ 0.05GB |
| E4 | Iconclass test 중 객체 코드 보유 이미지 | Grounding DINO 평가 | 약 400장 | T2 test에 포함 |
| E5 | SemArt train·val, 제목 기반 subject label | Subject 평가 (회화 전용) | 약 2,000–3,000장 | ≈ 0.3GB |
| E6 | WikiArt 288px (보유분) + E3 일부 | Abstention 평가 | 약 550장 | 추가 0GB |

- WikiArt는 **평가(E6)에만** 쓴다. 학습용 negative는 Iconclass 안에서 구한다(§4 T2).
- 학습(T)과 평가(E)는 §3의 중복 제거를 거쳐 서로 겹치지 않게 만든다.

---

## 1. 해상도

- 모든 이미지를 **긴 변 640px 사본 하나**로 저장한다(JPEG quality 90).
  - Detector는 640px을 그대로 쓴다.
  - SigLIP은 내부에서 224px로 줄여 쓴다.
  - Classifier의 객체 score도 640px detector 결과를 쓴다. 학습과 추론이 같은 경로를 탄다.
- 예외는 E6의 WikiArt 288px뿐이다. 평가 전용이라 학습 분포에는 영향이 없다. 다만 객체 score가 저해상도에서 약하게 나올 수 있다는 점을 평가 결과에 함께 적는다.

---

## 2. 데이터 수집

### 2.1 공개 데이터 다운로드

| ID | 출처 | 원본 형태 | 처리 방법 |
|---|---|---|---|
| T1 | Zenodo `10.5281/zenodo.6984525` | 분할 zip 여러 개 (각 0.6–2.3GB) | 파일 하나씩 받아 리사이즈한 뒤 원본은 삭제한다 |
| T2, E4 | HF `biglam/brill_iconclass` | 3.1GB, 이미지 + 코드 목록 | streaming으로 읽으면서 필터링·리사이즈한다 |
| T3, E2 | Zenodo `ArtDL.zip` | 3.6GB, 공식 split 포함 | 압축을 푼 뒤 sampling·리사이즈한다 |
| E1 | Zenodo / HF `NGonthier/IconArt` | 2.8GB (1.4GB × 2), VOC XML bbox | test split만 남긴다 |
| E3, E5 | Aston SemArt (`SemArt.zip`) | 3.3GB, CSV + comment | 한 번만 받는다. E3는 test split, E5는 train·val split에서 고르고, 나머지는 버린다 |
| E6 | 보유한 WikiArt 288px | 2GB | ID 목록만 뽑는다 |

- **IconArt**는 WikiCommons 이미지 5,955장으로 구성되고, test 2,977장 중 1,480장에 bounding box가 있다. Mary, Child_Jesus, crucifixion_of_Jesus, Saint_Sebastien, angel, nudity, ruins가 우리 subject·DEArt class와 직접 대응한다.
- **ArtDL test**에는 attribute 단위 bbox(4,166장, box 3,793개, 59 class)가 있다는 보고가 있다. 공식 패키지에 들어 있는지 먼저 확인하고, 있으면 E2에 bbox 평가를 추가한다.

### 2.2 SemArt 제목 기반 subject label (E5)

- **목적**: Iconclass AI Test Set의 판화·필사본 비중 문제를 보완해, **회화만으로** subject 성능을 평가한다.
- **대상**: SemArt **train + val** split(약 20k장) 중 type이 religious, mythological, historical, still-life인 작품이다. Test split은 E3에 쓰므로 겹치지 않는다. SemArt는 학습에 쓰지 않는다.
- **방법**: `TITLE`을 Claude가 만든 매칭 규칙 표(C5)로 Subject_Dictionary에 매칭한다. 외부 쿼리와 추가 다운로드가 없다.
- **수량**: subject당 최대 50장, 총 약 2,000–3,000장
- **Label 성격**: 제목은 대표 주제 하나만 담는 경우가 많아 label이 불완전하다. 따라서 주 지표는 top-1/top-3 accuracy로 하고, mAP는 참고로만 쓴다.
- 작가, 제목, 연도, type, school, timeframe을 manifest에 저장한다.

### 2.3 Claude가 직접 만드는 것 (이번 단계에서는 계획만 세운다)

검색으로 구할 수 없거나 만드는 비용이 낮은 항목만 만든다. **Bbox는 Claude가 그리지 않는다.** 위치 정확도를 보장할 수 없어서다.

| 항목 | 내용 | 규모 | 근거 자료 |
|---|---|---|---|
| **C1. SemArt gold annotation** (핵심) | 이미지 + title + 전문가 comment로 정답 JSON을 만든다: `subject_iconclass`, 도상학 객체(DEArt class), 객체별 의미, 근거 comment 문장 번호 | 200장 | SemArt comment, Iconclass 원문 |
| C2. Label mapping table | Iconclass 코드 → subject_id, IconArt class → subject·DEArt class, ArtDL class → subject, 보조 객체 → Iconclass 객체 코드 | 표 4개 | Subject_Dictionary, Iconclass data |
| C3. Grounding DINO prompt table | ① subject별 보조 탐지 prompt (예: `vanitas` → "hourglass . candle . soap bubble") ② YOLO 결과가 없을 때 쓰는 **일반 어휘 목록**(사전의 DEArt 밖 객체 + 회화에 흔한 일반 객체, token 한도에 맞춘 2–3개 묶음). Prompt 단어는 사전 `Object key`와 똑같이 쓴다 | 72행 + 어휘 약 60개 | Subject_Dictionary, Iconography_Dictionary |
| C4. 사전 의미 교차 검증 | `Iconography_Dictionary` 각 행의 의미를 IICONGRAPH(Wikidata·ArCo의 도상학 상징 KG)와 대조해 일치·불일치·없음을 표시한다 | 91행 | IICONGRAPH |
| C5. SemArt 제목 매칭 규칙 표 | subject별 **별칭**(예: `St Jerome`, `Saint Jerome`, `Penitent St Jerome` → `11H(JEROME)` / `Virgin and Child`, `Madonna and Child` → `11F4` / `Pietà`, `Lamentation` → `73D72`)과 **제외 규칙**(`Portrait of … as St …` 등). 제목에 subject가 둘 이상이면 multi-label로 처리하고, 판단이 애매하면 뺀다. 매칭 결과 중 무작위 100개를 **제목 텍스트만** 보고 검수한다 | 72행 + 검수 100건 | Subject_Dictionary, SemArt CSV |

- **C1이 "도상학 설명을 검증할 수 있는 그림 데이터셋"이다.** 우리 출력(subject, 객체, 객체 의미)을 전문가 comment에 근거한 정답과 항목별로 비교할 수 있다.
- C1 대상: SemArt test 중 religious, mythological, historical, still-life 160장과 portrait, landscape 40장이다. 뒤의 40장은 abstention 정답(`STYLE_ONLY`)이 된다.
- Claude가 만든 annotation은 사람이 무작위 20장을 검수하고, 일치율을 부록에 남긴다.

---

## 3. 중복 제거 (학습·평가 분리)

가장 비용이 낮은 **pHash 한 가지만** 쓴다.

- **방법**: `imagehash.phash`(64-bit)를 CPU로 계산한다. Hamming distance 8 이하면 같은 이미지로 본다.
- **비교 범위**: 모든 쌍을 비교하지 않고, **평가셋(E1, E3, E5) × 학습셋(T1–T3)**만 비교한다. 평가셋이 약 6,500장이라 numpy XOR 한 번으로 끝난다.
- **우선순위**: 겹치면 학습셋 쪽을 지운다. 평가셋은 수가 적고 다시 구하기 어렵기 때문이다.
- **E6(WikiArt)**: 화풍 모델의 val/test split에서만 뽑으므로, 화풍 모델과의 중복은 split 단계에서 이미 해결된다. 도상학 학습셋과는 화풍 범위가 달라 검사를 생략한다.
- **E4**: Iconclass test split 안에서 고르므로 T2 split이 중복 관리를 대신한다.
- **한계**: 같은 작품을 다른 사진으로 찍은 사본은 pHash로 잡히지 않을 수 있다. 이 점을 평가 결과에 적는다.
- 지운 이미지는 `dedup_log.csv`(삭제 ID, 대응 ID, Hamming distance)에 남긴다.

---

## 4. 데이터별 가공

### T1. DEArt (Detector)
1. 분할 zip을 하나씩 받아 긴 변 640px로 리사이즈한다.
2. Annotation을 **YOLO txt 형식**으로 바꾸고, 리사이즈 비율만큼 좌표를 변환한다.
3. Class 이름을 사전의 `DEArt class`와 맞추고, 70개 목록을 `deart_classes.json`으로 고정한다.
4. 공식 split이 없으면 iterative stratification으로 80/10/10으로 나눈다(class별 box 수 균형).
5. Pose label은 버린다.

### T2. Iconclass AI Test Set (Subject classifier)
1. 코드에서 qualifier(`(+…)`)를 지운다.
2. `Subject_Dictionary` 코드로 **prefix 매칭**해 multi-label을 만든다.
3. **Negative 구성**: 72개 subject에 하나도 매칭되지 않고, 풍경(`25H`), 초상(`61B`), 정물(`41E`) 코드를 가진 이미지를 all-zero label로 쓴다. 최대 3,000장이다.
4. 위 두 경우에 모두 해당하지 않는 이미지는 버린다.
5. **회화 필터**: 채도(HSV S 평균) 하위 이미지와, CLIP zero-shot에서 "engraving / drawing / manuscript page" 점수가 "painting"보다 높은 이미지를 버린다.
6. Positive는 subject당 최대 1,000장으로 cap을 둔다.
7. 긴 변 640px로 리사이즈한다.
8. 최상위 division 기준 stratified 80/10/10으로 split한다.

### T3. ArtDL (Subject classifier)
1. `11F(MARY)`를 `11F`로 바꾼다.
2. 공식 split을 따른다. train은 class당 최대 1,500장으로 cap을 둔다(Mary가 압도적으로 많다).
3. val과 test는 그대로 둔다(E2).
4. manifest에 `label_mask = artdl10`을 기록한다. 학습 때 이 10개 class에만 loss를 계산한다(나머지 62개 subject는 annotation이 없다).
5. 긴 변 640px로 리사이즈한다.

### E1. IconArt
- test split 2,977장만 남긴다. VOC XML을 COCO JSON으로 바꾼다.
- Class mapping(C2): `Mary`→`11F`, `Child_Jesus`→`11F4`, `crucifixion_of_Jesus`→`73D6` / DEArt `crucifixion`, `Saint_Sebastien`→`11H(SEBASTIAN)`, `angel`→DEArt `angel`, `nudity`→DEArt `nude`, `ruins`→Grounding DINO 대상(bbox 평가). `beard`, `capital`, `turban`은 뺀다.

### E3. SemArt test
- test split 1,069장 중 C1 대상 200장과, 같은 type의 여유분 200장을 남긴다.
- comment, title, type, school, timeframe을 manifest에 함께 저장한다.

### E4. Grounding DINO 평가셋 (Iconclass test에서 선택)
Claude가 이미지를 하나씩 확인하는 대신, **Iconclass 전문가 코드를 정답으로 쓴다.**

| 보조 객체 | Iconclass 코드 |
|---|---|
| hourglass | `23U22` |
| candle | `41B31` |
| scales | `46B3311` |
| mirror | `31A511` |
| rose | `25G41(ROSE)` |
| carnation | `25G41(CARNATION)` |
| soap bubble | `31A54611` |
| ruins | `41A9` |

- T2 test split에서 위 코드가 붙은 이미지를 객체당 최대 50장 고른다(회화 필터 통과분).
- Grounding DINO는 학습하지 않는 zero-shot 모델이므로, classifier의 test 이미지를 함께 써도 누수가 없다.
- **지표**:
  - **Image-level recall**: 코드가 붙은 이미지에서 해당 객체를 찾았는가
  - **오탐률**: E6의 근현대 추상·색면 작품(이 객체들이 거의 없다)에서 탐지가 나온 비율
  - Iconclass annotation은 불완전하므로(있어도 코드가 없을 수 있다) precision은 직접 계산하지 않는다.
- laurel wreath는 대응하는 객체 코드가 없어 평가에서 뺀다. ruins는 IconArt bbox로 위치 정확도까지 평가한다.

### E5. SemArt 제목 기반 subject 평가셋
1. SemArt CSV에서 train·val split과 대상 type만 남긴다.
2. 제목을 소문자로 바꾸고 문장부호를 지운 뒤, C5 표의 별칭으로 매칭한다. 제외 규칙에 걸리면 뺀다.
3. subject당 최대 50장으로 cap을 둔다.
4. 매칭된 이미지만 긴 변 640px로 리사이즈한다. 나머지 SemArt 이미지는 저장하지 않는다.
5. §3 중복 검사를 한다. SemArt의 출처(Web Gallery of Art)는 ArtDL 수집처와 겹칠 수 있다.

### E6. Abstention 평가셋
- WikiArt 288px 보유분 중 **화풍 모델의 val/test split**에서, 도상학 요소가 거의 없는 화풍(Abstract Expressionism, Color Field Painting, Minimalism, Cubism, Pop Art, Fauvism, Pointillism 등)을 골라 총 500장을 뽑는다. 정답은 `STYLE_ONLY`다.
- 여기에 E3 portrait·landscape 40장(정답 `STYLE_ONLY`)과, E1·E3의 도상학 회화(정답 `STYLE_AND_ICONOGRAPHY`)를 섞는다.
- 보유 데이터는 23개 class이고 화풍 모델은 20개 class다. 차이가 나는 class는 `class_map.json` 기준으로 맞춘다.

### 공통: style 입력 미리 계산
- 화풍 모델(`predict(image)`)을 T2, T3, E 이미지 전체에 돌려, 추론 입력과 같은 **top-1 형식**(`style`, `prob`)으로 manifest에 저장한다.
- τ_style = 0.35 규칙(`prob` < 0.35 → `uncertain`)은 **학습 코드에서 적용**한다. 원본 값은 그대로 보존한다.

---

## 5. 산출물

### 5.1 폴더 구조 (Drive)
```
iconography_data/
├── T1_deart/          images/, labels_yolo/, deart_classes.json, manifest.csv
├── T2_iconclass/      images/, manifest.csv            (E4 목록 포함)
├── T3_artdl/          images/, manifest.csv
├── E1_iconart/        images/, annotations_coco.json, manifest.csv
├── E3_semart/         images/, gold_annotation.jsonl, manifest.csv
├── E5_semart_title/   images/, manifest.csv
├── E6_abstention/     manifest.csv                     (이미지는 기존 WikiArt·E1·E3 파일을 참조한다)
├── mappings/          C2 mapping 표 4개, C3 prompt 표, C5 제목 매칭 규칙 표
├── dedup_log.csv
└── report/            §6 그림과 통계
```

### 5.2 공통 manifest 열
`image_id, source, split, path, width, height, phash, subject_codes, subject_ids, label_mask, eval_tags, style_top1, style_prob, artist, title, year, source_id`

- `subject_codes`: 세미콜론으로 구분한 Iconclass 코드. Negative는 빈 값이다.
- `label_mask`: `all`(T2) 또는 `artdl10`(T3)
- `eval_tags`: E4 객체 이름(`hourglass` 등), E6 정답(`STYLE_ONLY` 등)
- `source_id`: 원본 파일명, QID 등 출처 추적용 ID

### 5.3 크기 예산
| 셋 | 예상 크기 | 상한 |
|---|---|---|
| T1 | ≈ 1.5GB | 2GB |
| T2 | ≈ 1.5GB | 2GB |
| T3 | ≈ 1.5GB | 2GB |
| E1·E3·E5 합계 | ≈ 0.7GB | 각 2GB |
| **Drive 신규 사용량** | **≈ 5GB** (기존 WikiArt 2GB 별도) | 15GB |

상한을 넘으면 cap(T2 1,000 / T3 1,500)을 줄이거나 JPEG quality를 85로 낮춘다.

---

## 6. 품질 점검 (report/)
1. 셋별 이미지 수: 원본 → 필터링 → 중복 제거 → 최종, 단계별 막대그래프
2. Subject별 학습 샘플 수(T2 + T3 합산). 20장 미만 subject 목록을 표시한다
3. T2 positive / negative 비율
4. DEArt class별 box 수 (train/val/test)
5. 회화 필터의 제거 예시 grid (잘못 지운 회화가 없는지 눈으로 확인한다)
6. E4 객체별 이미지 수
7. 중복 제거 통계: 셋 쌍별 중복 수
8. Style 예측 분포: 셋별 top-1 style 막대그래프, `prob` 분포, `uncertain` 비율
9. 샘플 grid: subject별 4장, bbox를 그린 DEArt·IconArt 샘플

---

## 7. 노트북 구성

| 노트북 | 내용 |
|---|---|
| `01_collect.ipynb` | 공개 데이터 다운로드·리사이즈 (T1–T3, E1, E3), SemArt 제목 매칭 (E5, C5 표 사용), WikiArt ID 추출 (E6) |
| `02_label_dedup.ipynb` | Label 변환·mapping 적용, negative·E4 선택, pHash 중복 제거, split, style 예측 계산 |
| `03_report.ipynb` | §6 품질 점검 그림 생성, 최종 manifest 검증 |
| (Claude 작업) | C5는 `01` 실행 전에 만든다(E5 매칭에 필요하다). C1–C4는 `02` 완료 후, 최종 확정된 이미지에 대해서만 진행한다 |
