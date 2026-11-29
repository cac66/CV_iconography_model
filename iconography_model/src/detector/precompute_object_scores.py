import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch/ultralytics보다 먼저 실행해야 한다.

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

# subject_classifier/dataset.py가 쓰는 70-d "객체 max score" 벡터(plan §6.2)를 YOLO detector로
# 미리 추출해 저장한다. embed.py(SigLIP embedding)와 같은 자리에 쓰이는, 지금까지 빠져 있던 전처리 단계다.


def precompute(manifest_csv: Path, image_root: Path, out_dir: Path, weights: Path, classes_json: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = json.loads(classes_json.read_text(encoding="utf-8"))
    df = pd.read_csv(manifest_csv)

    detector = None  # 모두 이미 계산되어 있으면 모델을 아예 불러오지 않는다 (재실행 시 GPU 로딩 낭비 방지)
    for _, row in tqdm(df.iterrows(), total=len(df), desc=manifest_csv.name):
        out_path = out_dir / f"{row['image_id']}.npy"
        if out_path.exists():
            continue  # 중단 후 재실행 시 이미 끝난 것은 건너뛴다
        if detector is None:
            detector = YoloDetector(weights=weights)
        try:
            img = Image.open(image_root / row["path"])
            boxes = detector.detect(img)
            vec = np.array(detector.class_score_vector(boxes, classes), dtype=np.float32)
        except Exception as e:
            # 원본 이미지 파일이 실제로 없거나 깨진 경우(예: T3_artdl 일부 누락) 전체를 멈추지
            # 않고 건너뛴다 — 이 image_id는 .npy가 끝내 안 생기므로 dataset.py가 학습 때 걸러낸다.
            print(f'스킵 (이미지 로드/탐지 실패): {row["image_id"]} — {e}')
            continue
        # np.save는 파일명이 .npy로 안 끝나면 자동으로 .npy를 덧붙이므로, 임시 파일명도 .npy로
        # 끝나게 해야 한다 (안 그러면 os.replace가 엉뚱한 파일을 찾는다).
        tmp_path = out_dir / f"{row['image_id']}.tmp.npy"
        np.save(tmp_path, vec)
        # 쓰다가 중단돼도 out_path가 불완전한 상태로 남지 않도록, 임시 파일에 다 쓴 뒤 교체한다.
        os.replace(tmp_path, out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="YOLO detector로 70-d 객체 max score 벡터 미리 추출 (plan §6.2)")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--image_root", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=DETECTOR_WEIGHTS)
    ap.add_argument("--classes_json", type=Path, default=DEART_CLASSES_JSON)
    args = ap.parse_args()
    precompute(args.manifest, args.image_root, args.out_dir, args.weights, args.classes_json)
