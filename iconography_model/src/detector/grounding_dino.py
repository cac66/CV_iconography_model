import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch/transformers보다 먼저 실행해야 한다.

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

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"  # CUDA_VISIBLE_DEVICES=3 가 이미 물리 GPU 3으로 제한함
MODEL_ID = "IDEA-Research/grounding-dino-tiny"

# plan §6.1 보조 detector: subject별 prompt(C3a) 또는 일반 어휘(C3b)를 2-3개 묶음으로 나눠 zero-shot 탐지한다.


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
            # 최신 transformers에서 box_threshold -> threshold로 이름이 바뀌었다
            # (text_threshold는 그대로).
            threshold=self.box_threshold if box_threshold is None else box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        boxes = []
        # results["labels"]는 deprecated다(다음 transformers 버전부터 문자열 대신 정수 ID를
        # 돌려줄 예정 — HF 경고) — 이름 문자열이 보장되는 text_labels를 쓴다.
        for box, score, label in zip(results["boxes"], results["scores"], results["text_labels"]):
            boxes.append({"class": label, "score": float(score), "bbox": box.tolist()})
        return boxes

    def detect(self, image: Image.Image, phrases, chunk_size=AUX_PROMPT_CHUNK_SIZE, box_threshold=None):
        """phrases: 문자열 리스트. token 한도에 맞춰 chunk_size개씩 나눠 호출한다 (plan §6.1).

        box_threshold: 이 호출에서만 self.box_threshold 대신 쓸 threshold (예: 검증 패스는 더 높은
        값으로 같은 모델 인스턴스를 재사용 — 2026-12 '검증 + 추가 탐지' 구조 개편).
        """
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
    ap.add_argument("--prompts", nargs="+", default=["hourglass", "candle", "soap bubble"],
                     help="예: vanitas subject 단서. plan §6.1 C3a 참고")
    args = ap.parse_args()
    demo(args.image, args.prompts)
