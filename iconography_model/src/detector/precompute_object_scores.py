import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # GPU 3번으로 고정함

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from config import DEART_CLASSES_JSON, DETECTOR_WEIGHTS
from detector.infer_yolo import YoloDetector

# subject classifier 입력용 70차원 '객체 max score' 벡터를 YOLO detector로 미리 추출해 저장함


def precompute(manifest_csv: Path, image_root: Path, out_dir: Path, weights: Path, classes_json: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = json.loads(classes_json.read_text(encoding="utf-8"))
    df = pd.read_csv(manifest_csv)

    detector = None  # 처리할 게 없으면 모델을 로드하지 않음
    for _, row in tqdm(df.iterrows(), total=len(df), desc=manifest_csv.name):
        out_path = out_dir / f"{row['image_id']}.npy"
        if out_path.exists():
            continue
        if detector is None:
            detector = YoloDetector(weights=weights)
        try:
            img = Image.open(image_root / row["path"])
            boxes = detector.detect(img)
            vec = np.array(detector.class_score_vector(boxes, classes), dtype=np.float32)
        except Exception as e:
            print(f'스킵 (이미지 로드/탐지 실패): {row["image_id"]} — {e}')
            continue
        tmp_path = out_dir / f"{row['image_id']}.tmp.npy"
        np.save(tmp_path, vec)
        os.replace(tmp_path, out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="YOLO detector로 70-d 객체 max score 벡터 미리 추출")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--image_root", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=DETECTOR_WEIGHTS)
    ap.add_argument("--classes_json", type=Path, default=DEART_CLASSES_JSON)
    args = ap.parse_args()
    precompute(args.manifest, args.image_root, args.out_dir, args.weights, args.classes_json)
