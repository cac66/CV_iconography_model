import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch보다 먼저 실행해야 한다.

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from config import CLASSIFIER_CKPT_DIR, DEVICE
from subject_classifier.dataset import SubjectDataset
from subject_classifier.losses import AsymmetricLoss
from subject_classifier.model import SubjectClassifierMLP

# plan §7: batch 256 / epoch 50, fp32 (head만 학습), embedding은 미리 추출된 것을 사용.


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    all_logits, all_targets, all_masks, total_loss = [], [], [], 0.0
    for x, y, m in loader:
        x, y, m = x.to(DEVICE), y.to(DEVICE), m.to(DEVICE)
        logits = model(x)
        total_loss += loss_fn(logits, y, m).item() * x.size(0)
        all_logits.append(logits.cpu())
        all_targets.append(y.cpu())
        all_masks.append(m.cpu())
    logits = torch.cat(all_logits).numpy()
    targets = torch.cat(all_targets).numpy()
    masks = torch.cat(all_masks).numpy()
    probs = 1 / (1 + np.exp(-logits))
    return probs, targets, masks, total_loss / len(loader.dataset)


def save_checkpoint(path: Path, state: dict):
    """중단 시점에 파일이 깨지지 않도록 임시 파일에 쓴 뒤 교체한다 (원자적 저장)."""
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def best_threshold(probs, targets, masks, grid=np.arange(0.05, 0.96, 0.05)):
    """validation에서 F1이 최대가 되는 tau_subject를 찾는다 (plan §6.2)."""
    valid = masks > 0.5
    best_tau, best_f1 = 0.5, -1.0
    for tau in grid:
        preds = (probs >= tau).astype(np.float32)
        f1 = f1_score(targets[valid], preds[valid], average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)
    return best_tau, best_f1


def main():
    ap = argparse.ArgumentParser(description="Subject classifier 학습 (plan §6.2, §7)")
    ap.add_argument("--train_manifests", nargs="+", required=True)
    ap.add_argument("--val_manifests", nargs="+", required=True)
    ap.add_argument("--embeddings_dir", type=Path, required=True)
    ap.add_argument("--object_scores_dir", type=Path, required=True)
    ap.add_argument("--subject_ids_json", type=Path, required=True, help="72개 subject_id 순서 고정 목록")
    ap.add_argument("--style_classes_json", type=Path, required=True, help="style_model/data/meta.json의 id_to_style")
    ap.add_argument("--artdl_subject_ids", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--out_dir", type=Path, default=CLASSIFIER_CKPT_DIR)
    ap.add_argument("--no_resume", action="store_true", help="out_dir에 체크포인트가 있어도 처음부터 다시 학습한다")
    args = ap.parse_args()

    subject_ids = json.loads(args.subject_ids_json.read_text(encoding="utf-8"))
    style_meta = json.loads(args.style_classes_json.read_text(encoding="utf-8"))
    style_classes = [style_meta["id_to_style"][str(i)] for i in range(len(style_meta["id_to_style"]))]

    def make_loader(manifests, shuffle):
        from torch.utils.data import ConcatDataset
        datasets = [
            SubjectDataset(m, args.embeddings_dir, args.object_scores_dir, subject_ids, style_classes,
                            artdl_subject_ids=args.artdl_subject_ids)
            for m in manifests
        ]
        ds = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=4)

    train_loader = make_loader(args.train_manifests, shuffle=True)
    val_loader = make_loader(args.val_manifests, shuffle=False)

    model = SubjectClassifierMLP(num_style_classes=len(style_classes), num_subjects=len(subject_ids)).to(DEVICE)
    loss_fn = AsymmetricLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_val_f1, best_tau, patience_left = -1.0, 0.5, args.patience
    start_epoch = 1

    ckpt_path = args.out_dir / "last_checkpoint.pt"
    if ckpt_path.exists() and not args.no_resume:
        # PyTorch 2.6+ weights_only 기본값 변경 대응 (infer.py와 동일한 이유).
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        history = ckpt["history"]
        best_val_f1 = ckpt["best_val_f1"]
        best_tau = ckpt["best_tau"]
        patience_left = ckpt["patience_left"]
        start_epoch = ckpt["epoch"] + 1
        print(f"체크포인트에서 재개: {ckpt_path} (epoch {start_epoch}부터, best_val_f1={best_val_f1:.4f})")

    if start_epoch > args.epochs:
        print(f"이미 epoch {args.epochs}까지 완료되어 있습니다 (체크포인트: {ckpt_path}).")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y, m in train_loader:
            x, y, m = x.to(DEVICE), y.to(DEVICE), m.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y, m)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_loader.dataset)

        probs, targets, masks, val_loss = evaluate(model, val_loader, loss_fn)
        tau, f1 = best_threshold(probs, targets, masks)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(f1)
        print(f"epoch {epoch:03d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_macroF1={f1:.4f}  tau={tau:.2f}")

        if f1 > best_val_f1:
            best_val_f1, best_tau, patience_left = f1, tau, args.patience
            save_checkpoint(args.out_dir / "best_classifier.pt", {
                "model": model.state_dict(),
                "subject_ids": subject_ids,
                "style_classes": style_classes,
                "tau_subject": best_tau,
                "val_macro_f1": best_val_f1,
            })
        else:
            patience_left -= 1

        # epoch마다 재시작용 체크포인트를 남긴다 (중단 후 재실행 시 이 epoch부터 이어서 학습).
        save_checkpoint(ckpt_path, {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best_val_f1": best_val_f1,
            "best_tau": best_tau,
            "patience_left": patience_left,
        })

        if patience_left <= 0:
            print(f"early stopping (patience={args.patience})")
            break

    # 시각화: 학습 곡선 (plan 요청 - 결과를 시각적으로 확인)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Asymmetric Loss"); axes[0].legend()
    axes[1].plot(history["val_f1"], color="green")
    axes[1].set_title("Validation macro-F1")
    fig.tight_layout()
    fig_path = args.out_dir / "training_curves.png"
    fig.savefig(fig_path)
    print(f"학습 곡선 저장: {fig_path}  (best val macroF1={best_val_f1:.4f}, tau_subject={best_tau:.2f})")
    plt.show()


if __name__ == "__main__":
    main()
