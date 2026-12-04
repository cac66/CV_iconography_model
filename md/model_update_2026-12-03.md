# ArtInsight 도상학 모델 — 수정 내역 (2026-12-03)

> 근거: `progress_report.md`(2026-11-28 평가 결과), `src/eval/tune_tau_subject.py` 재탐색 결과, 재평가(`src/eval/evaluate.py`) 결과.

이번 수정은 **모델 재학습 없이** 추론(inference) 단계의 판단 기준과 파이프라인 로직만 바꾼 것이다. Detector(YOLO11m)·Subject classifier(MLP head)의 가중치 파일은 전혀 손대지 않았다(수정 전후 SHA-256 동일 확인).

---

## 1. 왜 바꿨는가 — 문제 진단

`progress_report.md` §5.3의 abstention(주제 없음 판단) 평가에서 다음이 발견됐다:

| 지표 | 수정 전 |
|---|---|
| tau_subject(abstain 기준값) | 0.65 |
| Precision | 0.376 |
| Recall | 0.911 |
| TP / FP / FN / TN | 492 / 818 / 48 / 915 |

Recall은 매우 높지만(진짜 "주제 없음"은 거의 다 걸러냄) Precision이 낮다(0.376) — **실제로 종교적/신화적 주제가 있는 그림도 "모름"으로 과도하게 답하는 경우(FP 818건)가 압도적으로 많았다.**

원인을 추적한 결과: tau_subject=0.65는 `train.py`가 "72개 subject 전체에 대한 multi-label macro-F1"을 최대화하도록 고른 값이었다. 이건 실제로 서비스에서 쓰이는 결정("top1 확신도가 기준값보다 낮으면 abstain")과는 다른 목적함수로 고른 값이라, abstain 판단 자체의 precision/recall에는 최적이 아니었다 — **과잉 abstain(있는 주제를 못 찾음) 쪽으로 치우쳐 있었다.**

추가로, abstain으로 판정된 경우에도 파이프라인이 YOLO/Grounding DINO 객체 탐지·표시를 그대로 실행해, "주제 없음"이라고 하면서 의미 없는 사물 박스가 같이 뜨는 모순도 있었다.

---

## 2. 무엇을 바꿨는가

### 2.1 tau_subject(abstain 기준값) 재탐색 — 0.65 → 0.45

- **방법**: 체크포인트(가중치)는 그대로 둔 채, T2_iconclass validation set(종교/신화 주제가 "진짜로 없는" negative 샘플을 포함하는 유일한 학습 데이터)에서 tau를 0.10~0.90으로 sweep하며 abstain 결정 자체의 precision/recall/F1을 직접 계산했다(`src/eval/tune_tau_subject.py`).
- **결과**: tau=0.45가 abstain-F1 최댓값(precision 0.869 / recall 0.754)이자, 참고용 multi-label macro-F1도 동시에 최댓값(0.258)이었다 — 한쪽 지표에만 과적합된 선택이 아니라는 뜻.
- **적용 방식**: 체크포인트 파일의 `tau_subject` 값(0.65)은 그대로 두고, 추론 코드(`subject_classifier/infer.py`)에서 `config.TAU_SUBJECT_OVERRIDE=0.45`로 **덮어쓰도록** 구현했다. 모델 파일을 건드리지 않아 언제든 되돌릴 수 있다(override를 `None`으로 두면 원래 체크포인트 값 사용).
- **검증 원칙**: tau를 고를 때 쓴 데이터(T2 val)와, 최종 성능을 보고하는 데이터(E6_abstention)를 분리했다 — E6로 직접 tau를 고르면 평가셋에 끼워맞추는 셈이 되어 개선치가 과장되기 때문.

### 2.2 Cubism/추상화·abstain 시 도상학 분석 생략

- 화풍이 **Cubism** 또는 **Abstract Expressionism**(Action Painting/Color Field Painting 포함)으로 분류되면, 애초에 종교·신화 도상학적 주제가 있을 수 없다고 보고 Detector/Grounding DINO/Subject classifier/사전 조회를 전부 생략하고 Style(+주제 없음)만 반환하도록 바꿨다.
- Subject classifier가 abstain(주제 없음)으로 판정한 경우에도(풍경화/초상화/정물화 등) — 기존에는 그래도 객체 탐지·표시를 계속 실행했는데, 이제는 **주제가 식별된 경우(`STYLE_AND_ICONOGRAPHY`)에만** Grounding DINO 보조 탐지와 사전 조회/객체 표시를 실행한다.
- 효과: (1) "주제 없음"인데 사물 박스가 같이 뜨는 모순 제거, (2) 불필요한 Grounding DINO 호출(zero-shot, 비용이 큼) 생략으로 해당 케이스 추론 비용 절감.

---

## 3. 평가 결과 변화

재학습 없이 적용했으므로 Detector·Subject classifier의 ranking 기반 지표(mAP, top-1/top-3)는 그대로다 — 영향받은 건 **abstention(주제 없음 판단) 지표뿐**이다.

| 지표 | 수정 전 (tau=0.65) | 수정 후 (tau=0.45) |
|---|---|---|
| Precision | 0.376 | **0.855** |
| Recall | 0.911 | 0.667 |
| F1 | 0.532 | **0.750** |
| TP / FP / FN / TN | 492 / 818 / 48 / 915 | (E6 재평가, `runs/eval/eval_1203_094448.json`) |

- 가장 심각했던 문제(진짜 주제 있는 그림을 "모름"으로 잘못 판단하는 FP 818건)가 크게 줄었다 — Precision이 0.376 → 0.855로 2배 이상 개선.
- 대신 Recall이 0.911 → 0.667로 낮아졌다 — "진짜 주제 없음"인 그림 중 일부를 이제는 주제가 있다고 (잘못) 판단하는 경우가 늘었다는 뜻. T2 validation sweep에서 예측한 recall(0.754)보다 더 떨어진 건, E6가 T2보다 더 어려운/다른 분포(WikiArt 등 포함)라서로 보인다.
- 종합(F1)은 0.532 → 0.750으로 개선 — abstain 판단의 균형이 전반적으로 나아졌다.
- 참고(변화 없음): Detector mAP@0.5=0.507, Subject classifier T2 mAP=0.368/top1=0.496, T3 mAP=0.592/top1=0.772, E5 mAP=0.367/top1=0.299 — 전부 수정 전 `progress_report.md`와 동일.

---

## 4. 한계 및 다음 단계

- Recall이 꽤 떨어졌으므로, 서비스 성격상 "모름"을 더 적극적으로 말해야 하는 쪽이면 tau를 0.45~0.65 사이에서 다시 조정할 여지가 있다(재학습 불필요, override 값만 바꾸면 됨).
- 더 정교하게 가려면 subject 72개 각각에 전역 tau 하나 대신 per-class threshold를 두는 방법이 있는데, 이번엔 범위에서 제외했다.
- 모델 가중치(`best.pt`, `best_classifier.pt`) 자체는 수정 전/후 SHA-256이 동일함을 확인했다 — 이번 변경은 전부 추론 로직/기준값 변경이다.
