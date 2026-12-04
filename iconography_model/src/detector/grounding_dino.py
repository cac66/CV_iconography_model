import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # GPU 3번으로 고정함

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/

import matplotlib.pyplot as plt
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from config import AUX_BOX_THRESHOLD, AUX_PROMPT_CHUNK_SIZE
from detector.infer_yolo import draw_boxes

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
MODEL_ID = "IDEA-Research/grounding-dino-tiny"

# 보조 detector: subject별 prompt 또는 일반 어휘를 묶음으로 나눠 zero-shot 탐지함


class GroundingDinoDetector:
    def __init__(self, model_id=MODEL_ID, box_threshold=AUX_BOX_THRESHOLD, text_threshold=0.25):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(DEVICE).eval()
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    @torch.no_grad()
    def _detect_chunk(self, image: Image.Image, phrases, box_threshold=None):
        text = " . ".join(phrases) + " ."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(DEVICE)
        outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.box_threshold if box_threshold is None else box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        boxes = []
        for box, score, label in zip(results["boxes"], results["scores"], results["text_labels"]):
            boxes.append({"class": label, "score": float(score), "bbox": box.tolist()})
        return boxes

    def detect(self, image: Image.Image, phrases, chunk_size=AUX_PROMPT_CHUNK_SIZE, box_threshold=None):
        """phrases를 chunk_size개씩 나눠 탐지함. box_threshold를 주면 이 호출에서만 적용함."""
        all_boxes = []
        for i in range(0, len(phrases), chunk_size):
            all_boxes.extend(self._detect_chunk(image, phrases[i:i + chunk_size], box_threshold=box_threshold))
        return all_boxes


def demo(image_path: Path, phrases):
    detector = GroundingDinoDetector()
    image = Image.open(image_path).convert("RGB")
    boxes = detector.detect(image, phrases)
    print(f"prompt={phrases} -> {len(boxes)}개 탐지 (box_threshold={detector.box_threshold})")
    for b in boxes:
        print(f"  {b['class']:20s} score={b['score']:.3f} bbox={[round(v, 1) for v in b['bbox']]}")

    vis = draw_boxes(image, boxes, numbered=False)
    plt.figure(figsize=(7, 7))
    plt.imshow(vis)
    plt.axis("off")
    plt.title("Grounding DINO zero-shot")
    out_path = image_path.parent / f"{image_path.stem}_gdino_vis.png"
    plt.savefig(out_path, bbox_inches="tight")
    print("시각화 저장:", out_path)
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Grounding DINO zero-shot 보조 detector 예시 실행")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--prompts", nargs="+", default=["hourglass", "candle", "soap bubble"])
    args = ap.parse_args()
    demo(args.image, args.prompts)
