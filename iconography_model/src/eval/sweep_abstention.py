import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch보다 먼저 실행해야 한다.

"""ENABLE_DINO_VERIFICATION x LOGIT_ADJ_TAU 2x2 스윕 — E6 abstention 회귀(precision 0.855 ->
0.61~0.68) 원인 분리용.

evaluate.py --tag로 4번 따로 돌리면 매번 style/YOLO/SigLIP/Grounding DINO를 전부 다시 로드해야
해서 느리다. 여기서는 IconographyPipeline을 한 번만 띄우고, pipeline 모듈의 전역
ENABLE_DINO_VERIFICATION 값과 classifier.logit_adj_bias만 4번 바꿔가며 E6_abstention을
재평가한다 — 모델 재로드 없이 순수 평가 시간만 4번 든다.

실행: python3 eval/sweep_abstention.py
결과: runs/eval/sweep_abstention_<run_id>.csv + 터미널에 baseline 포함 비교표.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from config import DATA_ROOT, DEVICE, SUBJECT_PRIORS_JSON, RUNS_DIR
import pipeline as pipeline_module

COMBOS = [
    ("verify_logitadj", True, 1.0),
    ("verify_nologitadj", True, 0.0),
    ("noverify_logitadj", False, 1.0),
    ("noverify_nologitadj", False, 0.0),
]

BASELINE_EVAL_JSON = RUNS_DIR / "eval" / "eval_1203_094448.json"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_abstention(pl, manifest_csv, data_root):
    df = pd.read_csv(manifest_csv)
    tp = fp = fn = tn = 0
    n_skipped = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="E6"):
        img_path = data_root / row["path"] if isinstance(row.get("path"), str) else None
        if img_path is None or not img_path.exists():
            n_skipped += 1
            continue
        try:
            image = Image.open(img_path).convert("RGB")
            result = pl.run(image)
        except Exception as e:
            log(f"스킵 (추론 실패): {row.get('image_id')} — {e}")
            n_skipped += 1
            continue
        predicted_abstain = result["subject"] is None or result["subject"]["abstain"]
        true_abstain = row["eval_tag"] == "STYLE_ONLY"
        if predicted_abstain and true_abstain:
            tp += 1
        elif predicted_abstain and not true_abstain:
            fp += 1
        elif not predicted_abstain and true_abstain:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall and (precision + recall) else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1, n_skipped=n_skipped)


def load_baseline_row():
    if not BASELINE_EVAL_JSON.exists():
        return None
    data = json.loads(BASELINE_EVAL_JSON.read_text(encoding="utf-8")).get("abstention") or {}
    p, r = data.get("precision"), data.get("recall")
    f1 = (2 * p * r / (p + r)) if p and r and (p + r) else None
    return dict(name="baseline(12/3)", tp=data.get("tp"), fp=data.get("fp"), fn=data.get("fn"),
                tn=data.get("tn"), precision=p, recall=r, f1=f1)


def main():
    manifest = DATA_ROOT / "E6_abstention" / "manifest.csv"
    assert manifest.exists(), f"{manifest} 없음"

    log("파이프라인 로딩 중 (한 번만, 이후 재사용)...")
    pl = pipeline_module.IconographyPipeline()

    priors = json.loads(Path(SUBJECT_PRIORS_JSON).read_text(encoding="utf-8"))
    eps = 1e-6
    log_priors = np.array(
        [np.log(priors.get(s, eps) + eps) for s in pl.classifier.subject_ids], dtype=np.float32
    )
    log_priors = log_priors - log_priors.mean()  # 중심화 (infer.py와 동일 — 평균 효과 0으로 맞춤)

    rows = []
    for name, verify, tau in COMBOS:
        pipeline_module.ENABLE_DINO_VERIFICATION = verify  # pipeline.run()이 참조하는 전역값을 직접 바꿔치기
        pl.classifier.logit_adj_bias = None if tau == 0 else torch.from_numpy(tau * log_priors).to(DEVICE)

        log(f"=== {name} (verify={verify}, logit_adj_tau={tau}) ===")
        result = run_abstention(pl, manifest, DATA_ROOT)
        result["name"] = name
        rows.append(result)
        log(f"{name}: {result}")

    def fmt(v, nd=4):
        if v is None:
            return "-"
        return f"{v:.{nd}f}" if isinstance(v, float) else str(v)

    header = f"{'combo':24s} {'tp':>5s} {'fp':>5s} {'fn':>5s} {'tn':>5s} {'precision':>10s} {'recall':>8s} {'F1':>8s}"
    print("\n" + header)
    print("-" * len(header))

    baseline = load_baseline_row()
    if baseline:
        print(f"{baseline['name']:24s} {fmt(baseline['tp'],0):>5s} {fmt(baseline['fp'],0):>5s} "
              f"{fmt(baseline['fn'],0):>5s} {fmt(baseline['tn'],0):>5s} {fmt(baseline['precision']):>10s} "
              f"{fmt(baseline['recall']):>8s} {fmt(baseline['f1']):>8s}")

    for r in rows:
        print(f"{r['name']:24s} {r['tp']:>5d} {r['fp']:>5d} {r['fn']:>5d} {r['tn']:>5d} "
              f"{fmt(r['precision']):>10s} {fmt(r['recall']):>8s} {fmt(r['f1']):>8s}")

    out_csv = RUNS_DIR / "eval" / f"sweep_abstention_{time.strftime('%m%d_%H%M%S')}.csv"
    pd.DataFrame(([baseline] if baseline else []) + rows).to_csv(out_csv, index=False)
    print(f"\n저장: {out_csv}")


if __name__ == "__main__":
    main()
