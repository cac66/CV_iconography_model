# ArtInsight 평가 데이터셋 안내 (팀 공유용)

> 이 문서는 `ArtInsight_submission.zip` 안의 `eval_data/` 폴더를 쓰기 위한 안내서다. 모델 설계 배경은
> `md/iconography_model_plan.md`, 데이터를 어떻게 모았는지는 `md/iconography_data_preprocessing_plan.md`,
> 실제 수치·평가 결과는 `md/progress_report.md`를 참고.

`eval_data/`에는 **평가에만 쓰는 데이터**가 들어있다 — 학습에 쓴 이미지 전체(T1/T2/T3의 train·val
풀)는 용량 문제로 빠져 있고, Detector·Subject classifier 평가를 재현하는 데 필요한 **test split만**
들어있다. E1·E3·E5·E6는 원래부터 평가 전용 셋이라 전체가 다 있다.

## 1. 폴더 구조와 각 셋의 용도·크기

| 폴더 | 용도 | 행 수 | 용량 | 비고 |
|---|---|---|---|---|
| `T1_deart/` | Detector(YOLO11m) 평가 — mAP@0.5 | 1,519장 (test split만) | 약 60MB | `manifest.csv`에는 train/val/test 전체 메타데이터가 있지만, **실제 이미지 파일은 test split만** 들어있다. `labels_yolo/`(YOLO 라벨 txt)와 `deart_classes.json`(70-class 순서)도 포함 |
| `T2_iconclass_test/` | Subject classifier 평가 — mAP/top-1/top-3 | 942장 | 약 57MB | Iconclass AI Test Set의 test split만 |
| `T3_artdl_test/` | Subject classifier 평가 — mAP/top-1/top-3 | 4,160장 | 약 376MB | ArtDL의 test split만. 10개 성인(saint) subject만 정답 있음(`label_mask=artdl10`) |
| `E1_iconart/` | Detector·전체 파이프라인 평가용 (전체 포함) | 1,480장 | 약 134MB | `annotations_coco.json` 포함(bbox 평가용) |
| `E3_semart/` | 사전 설명 품질 평가용 (전체 포함) | 293장 | 약 31MB | 사전 설명의 사람 검증(gold annotation)은 이번 범위에서 수행하지 않음 |
| `E5_semart_title/` | Subject classifier 평가용, 회화 전용 (전체 포함) | 2,209장 | 약 240MB | 제목 기반 라벨이라 완전하지 않음 — top-k 지표 위주로 참고 |
| `E6_abstention/` | Abstention(모름 응답) 평가용 | 2,773장 | 약 1MB | **이미지가 없다** — `manifest.csv`의 `path`가 `E1_iconart/`나 `E3_semart/`의 이미지를 그대로 가리킨다(WikiArt 쪽 행은 팀이 보유한 WikiArt 파일이 따로 필요). 그래서 용량이 1MB뿐이고, E1/E3 폴더가 같이 있어야 실제로 쓸 수 있다 |

각 폴더 밑의 `embeddings/`·`object_scores/`는 SigLIP 이미지 임베딩과 Detector 객체 점수를 **미리 계산해 캐싱해 둔 것**이다(이미지 1장당 작은 `.npy` 파일 하나). 평가 코드가 이걸 그대로 읽어서 매번 모델을 새로 돌리지 않고 빠르게 돌아간다. T1과 E6에는 이 폴더가 없다(둘 다 Subject classifier 평가 대상이 아님).

## 2. 이미지 공통 규격
- 모든 이미지는 **긴 변 640px로 리사이즈된 JPEG**다.
- 파일명은 `manifest.csv`의 `image_id` + `.jpg`.

## 3. `manifest.csv` 컬럼 설명

모든 폴더의 `manifest.csv`는 같은 공통 컬럼 구조를 쓴다(값이 없으면 빈 칸).

| 컬럼 | 의미 |
|---|---|
| `image_id` | 이미지 고유 ID. 파일명(`{image_id}.jpg`)과 매칭 |
| `source` | 원본 데이터셋 이름(DEArt / Iconclass_AI_Test_Set / ArtDL / IconArt / SemArt) |
| `split` | `train` / `val` / `test` (T1은 전체 split이 다 적혀있지만 이미지는 test만 포함) |
| `path` | 이 폴더가 속한 `eval_data/` 기준 상대경로 (예: `T1_deart/images/00014784.jpg`) |
| `width`, `height` | 리사이즈된 이미지의 실제 가로/세로 픽셀 |
| `phash` | 중복 검사에 쓴 perceptual hash |
| `subject_codes`, `subject_ids` | 매칭된 주제들. 여러 개면 세미콜론(`;`)으로 구분. T1은 비어 있음(사물 탐지용이라 주제 라벨 없음) |
| `label_mask` | T3(ArtDL)만 `artdl10` — 10개 주제만 정답이 있다는 표시 |
| `eval_tags` | 평가셋에서의 역할 표시(E3의 `gold_c1_target`/`spare`/`style_only`, E6의 `STYLE_ONLY`/`STYLE_AND_ICONOGRAPHY`) |
| `style_top1`, `style_prob` | 화풍 모델이 예측한 화풍 이름과 확신도. T1은 비어 있음 |
| `artist`, `title`, `year` | 원본 메타데이터(있는 경우만, 대부분 SemArt 계열에만 채워짐) |
| `source_id` | 원본 데이터셋에서의 원래 파일명/ID |

**T1(DEArt)의 사물 라벨은 `manifest.csv`에 없고 `labels_yolo/{image_id}.txt`에 따로 있다** — YOLO 형식(`class_id cx cy w h`, 0~1 정규화)이고, `class_id`는 `deart_classes.json` 리스트 순서와 매칭된다.

## 4. 알아둬야 할 한계
- **E1**: 계획상 2,977장이어야 했는데 1,480장만 확보됨(원인 미파악, 재수집 안 함).
- **E3**: 사전 설명이 실제 그림과 맞는지 사람이 검증하는 작업(gold annotation)은 이번 범위에서 하지 않음 — 사전(`ArtInsight_iconography_dictionary_EN.xlsx`)의 설명은 검증 없이 그대로 쓴다.
- **E5**: 라벨이 그림 제목 기반이라 공식 주제 코드보다 노이즈가 있다.
- **E6**: WikiArt 쪽 행(추상화 등 "주제 없음" 예시 일부)은 이미지가 이 패키지에 없다 — 팀이 보유한 WikiArt 원본이 있어야 그 부분까지 평가할 수 있다.
- 자세한 수치·배경·평가 결과는 `md/progress_report.md` 참고.
