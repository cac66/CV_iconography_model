import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch/transformers보다 먼저 실행해야 한다.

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

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"  # CUDA_VISIBLE_DEVICES=3 가 이미 물리 GPU 3으로 제한함

# plan §6.2: SigLIP ViT-B/16은 frozen으로 쓰고, embedding은 미리 추출해 저장한다.


class SiglipEmbedder:
    def __init__(self, model_name=SIGLIP_MODEL_NAME):
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(DEVICE).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def embed(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(DEVICE)
        # model.get_image_features(**inputs)에 기대지 않는다 — 이 transformers 버전에서는
        # pooling이 안 된 last_hidden_state(배치, 196패치, 768)를 그대로 돌려줘서 전부
        # (1, 196, 768) 모양으로 저장되는 사고가 실제로 났다. vision 인코더의 pooler_output을
        # 직접 써서 "196개 패치를 하나로 모은 768차원 벡터"를 명시적으로 받는다.
        pooled = self.model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
        vec = pooled[0].cpu().numpy().astype(np.float32)
        assert vec.ndim == 1, f"SigLIP pooling 결과가 1차원이 아닙니다: shape={vec.shape}"
        return vec


def precompute(manifest_csv: Path, image_root: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest_csv)
    embedder = None  # 모두 이미 계산되어 있으면 모델을 아예 불러오지 않는다 (재실행 시 GPU 로딩 낭비 방지)
    for _, row in tqdm(df.iterrows(), total=len(df), desc=manifest_csv.name):
        out_path = out_dir / f"{row['image_id']}.npy"
        if out_path.exists():
            continue  # 중단 후 재실행 시 이미 끝난 임베딩은 건너뛴다
        if embedder is None:
            embedder = SiglipEmbedder()
        try:
            img = Image.open(image_root / row["path"])
            buf = io.BytesIO()
            np.save(buf, embedder.embed(img))
        except Exception as e:
            # 원본 이미지 파일이 실제로 없거나 깨진 경우(예: T3_artdl 일부 누락) 전체를 멈추지
            # 않고 건너뛴다 — 이 image_id는 .npy가 끝내 안 생기므로 dataset.py가 학습 때 걸러낸다.
            print(f'스킵 (이미지 로드/인코딩 실패): {row["image_id"]} — {e}')
            continue
        # 쓰다가 중단돼도 out_path가 불완전한 상태로 남지 않도록, 임시 파일에 다 쓴 뒤 교체한다.
        tmp_path = out_dir / f"{row['image_id']}.npy.tmp"
        tmp_path.write_bytes(buf.getvalue())
        os.replace(tmp_path, out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SigLIP frozen embedding 미리 추출 (plan §6.2)")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--image_root", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()
    precompute(args.manifest, args.image_root, args.out_dir)
