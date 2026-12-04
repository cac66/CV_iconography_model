import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # GPU 3번으로 고정함

import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoModel, AutoProcessor

from config import SIGLIP_MODEL_NAME

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# SigLIP ViT-B/16을 frozen으로 쓰고, embedding을 미리 추출해 저장함


class SiglipEmbedder:
    def __init__(self, model_name=SIGLIP_MODEL_NAME):
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(DEVICE).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def embed(self, image: Image.Image) -> np.ndarray:
        """vision 인코더의 pooler_output을 써서 768차원 벡터 1개를 반환함."""
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(DEVICE)
        pooled = self.model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
        vec = pooled[0].cpu().numpy().astype(np.float32)
        assert vec.ndim == 1, f"SigLIP pooling 결과가 1차원이 아닙니다: shape={vec.shape}"
        return vec


def precompute(manifest_csv: Path, image_root: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest_csv)
    embedder = None  # 처리할 게 없으면 모델을 로드하지 않음
    for _, row in tqdm(df.iterrows(), total=len(df), desc=manifest_csv.name):
        out_path = out_dir / f"{row['image_id']}.npy"
        if out_path.exists():
            continue
        if embedder is None:
            embedder = SiglipEmbedder()
        try:
            img = Image.open(image_root / row["path"])
            buf = io.BytesIO()
            np.save(buf, embedder.embed(img))
        except Exception as e:
            print(f'스킵 (이미지 로드/인코딩 실패): {row["image_id"]} — {e}')
            continue
        tmp_path = out_dir / f"{row['image_id']}.npy.tmp"
        tmp_path.write_bytes(buf.getvalue())
        os.replace(tmp_path, out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SigLIP frozen embedding 미리 추출")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--image_root", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()
    precompute(args.manifest, args.image_root, args.out_dir)
