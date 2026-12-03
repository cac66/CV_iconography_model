import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch보다 먼저 실행해야 한다.

"""tau_subject(abstention 기준값) 재탐색 — 모델 재학습 없이 threshold만 바꿔서 성능을 개선할 수 있는지 확인한다.

배경(progress_report.md §5.3): 지금 체크포인트에 저장된 tau_subject=0.65는 train.py의
best_threshold()가 "72개 subject에 대한 multi-label macro-F1"을 최대화하도록 고른 값이다.
하지만 실제로 쓰이는 건 그 값과는 다른 결정 — "top1 score < tau면 abstain(주제 없음)" —이고,
이 결정의 품질(precision/recall)은 E6_abstention 평가에서만 따로 측정된다
(precision=0.376, recall=0.911 — FP 818, FN 48). 즉 tau가 "주제 분류 성능"에는 최적이지만
"abstain 여부 판단"에는 최적이 아닐 수 있다 — 그래서 이 스크립트는 같은 체크포인트로
tau만 바꿔가며 abstain 결정의 precision/recall/F1이 어떻게 바뀌는지 직접 보여준다.

ground truth로는 T2_iconclass val을 쓴다 — T2는 "진짜로 주제가 없는" negative 샘플(풍경/초상/
정물)을 실제로 포함하는 유일한 학습용 데이터라, "이 이미지는 주제가 있어야 하는가"를 label_mask
없이 그대로 판정할 수 있다(T3/ArtDL은 10개 saint만 보는 masked label이라 "전부 0"이 "진짜 주제
없음"을 뜻하지 않는다 — 그래서 여기서는 제외한다). E6_abstention(최종 평가셋)은 건드리지 않고,
맨 마지막에 고른 tau 하나만 거기 적용해서 실제 개선 여부를 확인하는 식으로 쓰면 된다
(E6로 직접 tau를 고르면 평가셋에 끼워맞추는 것이 되어 보고된 개선이 과장될 수 있다).

실행 예:
  python3 src/eval/tune_tau_subject.py \
      --val_manifest /path/to/T2_iconclass/manifest_val.csv \
      --embeddings_dir ~/cv_art_data/embeddings \
      --object_scores_dir ~/cv_art_data/object_scores \
      --ckpt runs/subject_classifier/best_classifier.pt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

from config import CLASSIFIER_CKPT, DEVICE, RUNS_DIR
from subject_classifier.dataset import SubjectDataset
from subject_classifier.model import SubjectClassifierMLP

OUT_DIR = RUNS_DIR / "eval"


@torch.no_grad()
def run_inference(ckpt_path, val_manifest, embeddings_dir, object_scores_dir):
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    subject_ids, style_classes = ckpt["subject_ids"], ckpt["style_classes"]

    model = SubjectClassifierMLP(
        num_style_classes=len(style_classes), num_subjects=len(subject_ids)
    ).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # artdl_subject_ids를 안 주면 모든 행의 mask가 전부 1이 된다(dataset.py) — T2처럼
    # "진짜 전체 72개 중 전부 0"을 그대로 믿을 수 있는 데이터에만 이 스크립트를 쓰는 전제와 맞다.
    ds = SubjectDataset(val_manifest, embeddings_dir, object_scores_dir, subject_ids, style_classes)
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4)

    all_logits, all_targets = [], []
    for x, y, _m in loader:
        logits = model(x.to(DEVICE))
        all_logits.append(logits.cpu())
        all_targets.append(y)
    probs = torch.sigmoid(torch.cat(all_logits)).numpy()
    targets = torch.cat(all_targets).numpy()
    return probs, targets, ckpt.get("tau_subject")


def sweep(probs, targets, grid):
    """각 tau에서: (a) abstain 결정 precision/recall/F1  (b) 참고용 multi-label macro-F1."""
    top1 = probs.max(axis=1)
    true_abstain = targets.sum(axis=1) == 0  # T2에서는 "72개 다 0" = 진짜로 주제 없는 이미지

    rows = []
    for tau in grid:
        pred_abstain = top1 < tau

        tp = int(np.sum(pred_abstain & true_abstain))
        fp = int(np.sum(pred_abstain & ~true_abstain))
        fn = int(np.sum(~pred_abstain & true_abstain))
        tn = int(np.sum(~pred_abstain & ~true_abstain))
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        f1_abstain = (
            2 * precision * recall / (precision + recall)
            if precision and recall and (precision + recall) > 0 else 0.0
        )

        preds_multilabel = (probs >= tau).astype(np.float32)
        f1_multilabel = f1_score(targets, preds_multilabel, average="macro", zero_division=0)

        rows.append(dict(
            tau=round(float(tau), 2), tp=tp, fp=fp, fn=fn, tn=tn,
            abstain_precision=precision, abstain_recall=recall, abstain_f1=f1_abstain,
            multilabel_macro_f1=f1_multilabel,
        ))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val_manifest", type=Path, required=True,
                     help="T2_iconclass val manifest (negative 포함 데이터만 — T3/ArtDL은 쓰지 말 것)")
    ap.add_argument("--embeddings_dir", type=Path, required=True)
    ap.add_argument("--object_scores_dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=CLASSIFIER_CKPT)
    ap.add_argument("--grid_start", type=float, default=0.10)
    ap.add_argument("--grid_stop", type=float, default=0.90)
    ap.add_argument("--grid_step", type=float, default=0.05)
    ap.add_argument("--apply_tau", type=float, default=None,
                     help="지정하면 원본 체크포인트는 그대로 두고, tau_subject만 이 값으로 바꾼 "
                          "사본을 --save_ckpt(기본: best_classifier.tau<값>.pt)에 저장한다.")
    ap.add_argument("--save_ckpt", type=Path, default=None)
    args = ap.parse_args()

    probs, targets, current_tau = run_inference(args.ckpt, args.val_manifest, args.embeddings_dir, args.object_scores_dir)
    grid = np.arange(args.grid_start, args.grid_stop + 1e-9, args.grid_step)
    rows = sweep(probs, targets, grid)

    print(f"{'tau':>5} {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5} {'prec':>7} {'recall':>7} {'F1(abstain)':>12} {'F1(multilabel)':>15}")
    for r in rows:
        mark = " <- 현재 체크포인트 tau" if current_tau is not None and abs(r["tau"] - current_tau) < 1e-6 else ""
        print(f"{r['tau']:5.2f} {r['tp']:5d} {r['fp']:5d} {r['fn']:5d} {r['tn']:5d} "
              f"{(r['abstain_precision'] or 0):7.3f} {(r['abstain_recall'] or 0):7.3f} "
              f"{r['abstain_f1']:12.3f} {r['multilabel_macro_f1']:15.3f}{mark}")

    best_abstain_f1 = max(rows, key=lambda r: r["abstain_f1"])
    best_multilabel = max(rows, key=lambda r: r["multilabel_macro_f1"])
    print()
    print(f"[참고] 현재 체크포인트 tau_subject = {current_tau}")
    print(f"[제안] abstain 결정 F1 최대: tau={best_abstain_f1['tau']} "
          f"(precision={best_abstain_f1['abstain_precision']:.3f}, recall={best_abstain_f1['abstain_recall']:.3f})")
    print(f"[참고] multi-label macro-F1 최대(=train.py가 고르는 기준): tau={best_multilabel['tau']} "
          f"(multilabel_macro_f1={best_multilabel['multilabel_macro_f1']:.3f})")
    print("다음 단계: 위에서 고른 tau를 체크포인트의 tau_subject에 덮어써서 "
          "src/eval/evaluate.py의 E6_abstention 결과가 실제로 좋아지는지 한 번만 확인할 것 "
          "(E6로 직접 tau를 고르면 안 됨 — 평가셋에 끼워맞추는 셈이 된다).")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "tau_subject_sweep.json"
    out_path.write_text(json.dumps({
        "current_tau_subject": current_tau, "val_manifest": str(args.val_manifest), "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n결과 저장: {out_path}")

    if args.apply_tau is not None:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        ckpt["tau_subject"] = float(args.apply_tau)
        save_path = args.save_ckpt or args.ckpt.with_name(
            f"{args.ckpt.stem}.tau{args.apply_tau:.2f}{args.ckpt.suffix}"
        )
        torch.save(ckpt, save_path)
        print(f"tau_subject={args.apply_tau}로 바꾼 체크포인트 저장: {save_path} "
              f"(원본 {args.ckpt}은 그대로 둠)")


if __name__ == "__main__":
    main()
