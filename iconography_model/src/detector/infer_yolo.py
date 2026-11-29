import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch/ultralytics보다 먼저 실행해야 한다.

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from config import DETECTOR_WEIGHTS, YOLO_SCORE_THRESHOLD

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"  # CUDA_VISIBLE_DEVICES=3 가 이미 물리 GPU 3으로 제한함


class YoloDetector:
    def __init__(self, weights=DETECTOR_WEIGHTS, score_threshold=YOLO_SCORE_THRESHOLD):
        self.model = YOLO(str(weights))
        self.score_threshold = score_threshold

    def detect(self, image):
        """image: PIL.Image 또는 경로. 반환: [{"class": str, "score": float, "bbox": [x1,y1,x2,y2]}, ...]"""
        result = self.model.predict(source=image, device=DEVICE, verbose=False)[0]
        names = result.names
        boxes = []
        for b in result.boxes:
            score = float(b.conf[0])
            if score < self.score_threshold:
                continue
            cls_id = int(b.cls[0])
            xyxy = b.xyxy[0].tolist()
            boxes.append({"class": names[cls_id], "score": score, "bbox": xyxy})
        return boxes

    def class_score_vector(self, boxes, class_list):
        """plan §6.2: classifier 입력에 들어가는 70-d '객체 max score' 벡터."""
        vec = [0.0] * len(class_list)
        idx = {c: i for i, c in enumerate(class_list)}
        for b in boxes:
            i = idx.get(b["class"])
            if i is not None:
                vec[i] = max(vec[i], b["score"])
        return vec


def draw_boxes(image: Image.Image, boxes, numbered=True):
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    for i, b in enumerate(boxes, start=1):
        x1, y1, x2, y2 = b["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        label = f"{i}. {b['class']} {b['score']:.2f}" if numbered else f"{b['class']} {b['score']:.2f}"
        draw.text((x1 + 2, max(0, y1 - 14)), label, fill=(255, 0, 0))
    return img


def demo(image_path: Path, weights: Path):
    detector = YoloDetector(weights=weights)
    image = Image.open(image_path)
    boxes = detector.detect(image)
    print(f"{len(boxes)}개 객체 탐지 (score >= {detector.score_threshold}):")
    for b in boxes:
        print(f"  {b['class']:20s} score={b['score']:.3f} bbox={[round(v, 1) for v in b['bbox']]}")

    vis = draw_boxes(image, boxes)
    plt.figure(figsize=(7, 7))
    plt.imshow(vis)
    plt.axis("off")
    plt.title(f"YOLO11m DEArt detector — {len(boxes)} objects")
    out_path = image_path.parent / f"{image_path.stem}_yolo_vis.png"
    plt.savefig(out_path, bbox_inches="tight")
    print("시각화 저장:", out_path)
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="학습된 YOLO11m DEArt detector로 예시 이미지 추론 + 시각화")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=DETECTOR_WEIGHTS)
    args = ap.parse_args()

    if not args.weights.exists():
        print(f"[안내] 아직 학습된 가중치가 없습니다: {args.weights}")
        print("먼저 train_yolo.py로 학습하거나 --weights로 다른 체크포인트를 지정하세요.")
    else:
        demo(args.image, args.weights)
