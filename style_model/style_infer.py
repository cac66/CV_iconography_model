import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # GPU 3번으로 고정함

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from tqdm.auto import tqdm

# iconography_model/src/pipeline.py가 이 모듈을 import해서 top-1 style을 받아감

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
TIMM_NAME = "convnext_tiny.fb_in22k"
DATA_DIR = Path(__file__).resolve().parent / "data"


class ArtStyleNet(nn.Module):
    """ConvNeXt-tiny 백본 + 분류 head. 추론에서는 aux head 없이 씀."""

    def __init__(self, timm_name, num_classes, multistage=False):
        super().__init__()
        self.multistage = multistage
        if multistage:
            self.backbone = timm.create_model(timm_name, pretrained=False, features_only=True, out_indices=(2, 3))
            dims = self.backbone.feature_info.channels()
            self.ln2, self.ln3 = nn.LayerNorm(dims[0]), nn.LayerNorm(dims[1])
            feat_dim = sum(dims)
        else:
            self.backbone = timm.create_model(timm_name, pretrained=False, num_classes=0)
            feat_dim = self.backbone.num_features
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        if self.multistage:
            f2, f3 = self.backbone(x)
            feat = torch.cat([self.ln2(f2.mean((2, 3))), self.ln3(f3.mean((2, 3)))], dim=1)
        else:
            feat = self.backbone(x)
        return self.fc(feat)


class StyleModel:
    def __init__(self, data_dir=DATA_DIR, device=DEVICE):
        self.device = device
        self.meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
        self.temperature = json.loads((data_dir / "temperature.json").read_text(encoding="utf-8"))["temperature"]
        self.classes = [self.meta["id_to_style"][str(i)] for i in range(len(self.meta["id_to_style"]))]
        self.merged_from = self.meta.get("merged_from", {})
        self.size = self.meta["input_size"]
        self.ratio = self.meta["resize_ratio"]
        self.use_flip = self.meta["tta"]["flip"]

        self.model = ArtStyleNet(TIMM_NAME, len(self.classes), multistage=(self.meta["arch"] == "multistage")).to(device)
        ckpt = torch.load(data_dir / "best_model_fp32.pth", map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.model.eval()

        tmp = timm.create_model(TIMM_NAME, pretrained=False, num_classes=0)
        cfg = timm.data.resolve_model_data_config(tmp)
        self.mean = np.array(cfg["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(cfg["std"], dtype=np.float32).reshape(3, 1, 1)
        del tmp

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        img = img.convert("RGB")
        w, h = img.size
        s = int(self.size * self.ratio) / min(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        w, h = img.size
        l, t = (w - self.size) // 2, (h - self.size) // 2
        img = img.crop((l, t, l + self.size, t + self.size))
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        x = (x - self.mean) / self.std
        return torch.from_numpy(x).float()

    @torch.no_grad()
    def predict_top1(self, img: Image.Image) -> dict:
        """{"style": ..., "prob": ...} 딕셔너리를 반환함."""
        x = self.preprocess(img).unsqueeze(0).to(self.device)
        logit = self.model(x)
        if self.use_flip:
            logit = (logit + self.model(torch.flip(x, dims=[3]))) / 2
        prob = torch.softmax(logit / self.temperature, dim=1)[0].cpu().numpy()
        i1 = int(prob.argmax())
        out = {"style": self.classes[i1], "prob": round(float(prob[i1]), 4)}
        if self.classes[i1] in self.merged_from and len(self.merged_from[self.classes[i1]]) > 1:
            out["merged_from"] = self.merged_from[self.classes[i1]]
        return out


def run_on_dir(model: StyleModel, in_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in exts)
    results = []
    for fp in tqdm(files, desc="style inference"):
        try:
            top1 = model.predict_top1(Image.open(fp))
            row = {"file": fp.name, "top1": top1}
            results.append(row)
            print(f"{fp.name:32s} top1={top1['style']} ({top1['prob']:.3f})")
        except Exception as e:
            results.append({"file": fp.name, "error": str(e)})
            print(f"{fp.name:32s} 실패: {e}")

    for r in results:
        if "error" not in r:
            stem = Path(r["file"]).stem
            json.dump(r, open(out_dir / f"{stem}.style.json", "w"), ensure_ascii=False, indent=1)
    json.dump(results, open(out_dir / "style_results.json", "w"), ensure_ascii=False, indent=1)
    print(f"{len(results)}개 결과 저장 -> {out_dir}")
    return results


def visualize(in_dir: Path, results: list):
    """예시 이미지와 top-1 결과를 격자로 보여줌."""
    ok = [r for r in results if "error" not in r]
    if not ok:
        print("시각화할 결과가 없습니다.")
        return
    cols = 4
    rows = max(1, math.ceil(len(ok) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    axes = np.atleast_2d(axes)
    for i, r in enumerate(ok):
        ax = axes[i // cols, i % cols]
        img = Image.open(in_dir / r["file"]).convert("RGB")
        ax.imshow(img); ax.axis("off")
        p = r["top1"]["prob"]
        note = "" if p >= 0.5 else "  (낮은 확신)"
        ax.set_title(f"{r['top1']['style']}  {p:.2f}{note}", fontsize=9, loc="left")
    for ax in axes.ravel()[len(ok):]:
        ax.axis("off")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="화풍 모델(ConvNeXt-tiny multistage) 추론 — top-1 style만 JSON으로 출력")
    ap.add_argument("--in_dir", type=Path, default=Path(__file__).resolve().parent / "inputs")
    ap.add_argument("--out_dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    ap.add_argument("--no_viz", action="store_true")
    args = ap.parse_args()

    args.in_dir.mkdir(parents=True, exist_ok=True)
    model = StyleModel()
    print(f"class 수={len(model.classes)}  arch={model.meta['arch']}  size={model.size}  T={model.temperature}")
    results = run_on_dir(model, args.in_dir, args.out_dir)
    if not args.no_viz:
        visualize(args.in_dir, results)
