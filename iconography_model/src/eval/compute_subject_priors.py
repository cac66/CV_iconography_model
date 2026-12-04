import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정 (torch 안 쓰지만 호출부 일관성)

"""2026-12 모델 개선 아이디어 ③ logit adjustment용 subject 빈도(prior) 계산.

train.py가 실제로 학습에 쓴 것과 '동일한' --train_manifests 목록을 그대로 넘겨서 돌린다
(검증/테스트 split은 넣지 않는다 — prior는 학습 분포를 반영해야 한다).

72개 subject 각각이 train manifest들 전체에서 얼마나 자주 양성(positive)으로 등장하는지
세어서 0~1 빈도로 정규화해 JSON으로 저장한다. subject_classifier/infer.py가 이 파일이
있으면 자동으로 읽어 logit adjustment에 쓴다(config.LOGIT_ADJ_TAU, SUBJECT_PRIORS_JSON).

재학습 불필요 — 학습된 체크포인트는 그대로 두고 추론 시점에만 영향을 준다. 따라서 데이터를
추가/교체한 뒤(예: hard negative 보강)에도 재학습 없이 이 스크립트만 다시 돌리면 된다.

실행 예:
  python3 src/eval/compute_subject_priors.py \
      --train_manifests /path/T2_iconclass/manifest_train.csv /path/T3_artdl/manifest_train.csv \
      --subject_ids_json /path/mappings/subject_ids_72.json \
      --out runs/subject_classifier/subject_priors.json
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from config import SUBJECT_PRIORS_JSON


def compute_priors(train_manifests, subject_ids):
    counts = {s: 0 for s in subject_ids}
    n_rows = 0
    for manifest_csv in train_manifests:
        df = pd.read_csv(manifest_csv)
        n_rows += len(df)
        for cell in df.get("subject_ids", pd.Series(dtype=str)).fillna(""):
            for s in str(cell).split(";"):
                s = s.strip()
                if s in counts:
                    counts[s] += 1
    if n_rows == 0:
        raise ValueError("train_manifests에 행이 하나도 없습니다.")

    # 0건인 subject는 eps로 바닥을 깔아둔다 — log(0)을 피하기 위함(infer.py에서도 이중으로
    # eps를 더하지만, 여기서도 0.0을 그대로 저장하면 사람이 읽을 때 헷갈리니 미리 처리).
    eps = 1e-6
    priors = {s: max(c / n_rows, eps) for s, c in counts.items()}
    return priors, n_rows


def main():
    ap = argparse.ArgumentParser(description="subject 빈도(prior) 계산 — logit adjustment용")
    ap.add_argument("--train_manifests", nargs="+", required=True,
                     help="train.py --train_manifests에 쓴 것과 동일한 파일 목록(검증/테스트 제외)")
    ap.add_argument("--subject_ids_json", type=Path, required=True, help="72개 subject_id 순서 고정 목록")
    ap.add_argument("--out", type=Path, default=SUBJECT_PRIORS_JSON)
    args = ap.parse_args()

    subject_ids = json.loads(args.subject_ids_json.read_text(encoding="utf-8"))
    priors, n_rows = compute_priors(args.train_manifests, subject_ids)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(priors, ensure_ascii=False, indent=2), encoding="utf-8")

    ranked = sorted(priors.items(), key=lambda kv: -kv[1])[:10]
    print(f"학습 행 {n_rows}개에서 subject prior 계산 완료 -> {args.out}")
    print("빈도 상위 10개 (logit adjustment로 가장 많이 벌점 받는 subject):")
    for s, p in ranked:
        print(f"  {s:25s} {p:.4f}")


if __name__ == "__main__":
    main()
