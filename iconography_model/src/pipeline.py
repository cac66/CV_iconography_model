import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")  # 기본 GPU 3번 고정. 반드시 import torch보다 먼저 실행해야 한다.

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))          # iconography_model/src
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "style_model"))  # style_model/

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from config import (
    DEART_CLASSES_JSON, DETECTOR_WEIGHTS, CLASSIFIER_CKPT,
    AUX_PROMPT_CHUNK_SIZE, FALLBACK_TOP_K, TAU_STYLE, NON_ICONOGRAPHIC_STYLES,
)
from dictionary import get_dictionary
from detector.infer_yolo import YoloDetector, draw_boxes
from detector.grounding_dino import GroundingDinoDetector
from subject_classifier.infer import SubjectClassifierInfer

# 전체 파이프라인: 이미지 -> style(화풍 모델) + detector + subject classifier -> 사전 조회 -> 웹 출력 구조 (plan 전체)


class IconographyPipeline:
    def __init__(self, detector_weights=DETECTOR_WEIGHTS, classifier_ckpt=CLASSIFIER_CKPT,
                 deart_classes_json=DEART_CLASSES_JSON):
        self.dictionary = get_dictionary()

        from style_infer import StyleModel  # style_model/style_infer.py
        self.style_model = StyleModel()

        self.deart_classes = []
        if Path(deart_classes_json).exists():
            self.deart_classes = json.loads(Path(deart_classes_json).read_text(encoding="utf-8"))

        self.detector = None
        if Path(detector_weights).exists():
            self.detector = YoloDetector(weights=detector_weights)
        else:
            print(f"[안내] YOLO detector 가중치 없음: {detector_weights}. 1차 detector 단계는 생략됩니다.")

        self.classifier = None
        if Path(classifier_ckpt).exists():
            self.classifier = SubjectClassifierInfer(ckpt_path=classifier_ckpt)
        else:
            print(f"[안내] Subject classifier 체크포인트 없음: {classifier_ckpt}. subject 예측 단계는 생략됩니다.")

        self._aux_detector = None  # lazy: Grounding DINO 가중치는 처음 쓸 때만 다운로드/로드

    @property
    def aux_detector(self):
        if self._aux_detector is None:
            self._aux_detector = GroundingDinoDetector()
        return self._aux_detector

    # ---- plan §4 객체 표시 규칙 ----
    def _select_displayed_objects(self, yolo_boxes, aux_boxes, predicted_subject_code):
        visual_cues = set(self.dictionary.visual_cues_for_subject(predicted_subject_code)) if predicted_subject_code else set()
        shown = []
        for b in yolo_boxes:
            if b["class"] in visual_cues or self.dictionary.is_strong_symbol(b["class"]):
                shown.append(b)
        for b in aux_boxes:
            if self.dictionary.auxiliary_object_code(b["class"]) is not None:
                shown.append(b)

        if not shown:  # 규칙 5: 비지 않게 — score 상위 5개를 이름만 표시
            pool = sorted(yolo_boxes + aux_boxes, key=lambda b: -b["score"])[:FALLBACK_TOP_K]
            shown = [{**b, "name_only": True} for b in pool]
        return shown

    def _maybe_run_aux_detector(self, image, predicted_subject_id, yolo_boxes):
        prompts = []
        # 조건 ①: 예측 subject에 DEArt 밖 단서가 있을 때
        if predicted_subject_id:
            prompt_str = self.dictionary.subject_prompt(predicted_subject_id)
            if prompt_str:
                prompts = [p.strip() for p in prompt_str.split(".") if p.strip()]
        # 조건 ②: YOLO 탐지 결과가 없을 때 -> 일반 어휘 목록
        if not yolo_boxes:
            for chunk in self.dictionary.general_vocabulary_chunks(AUX_PROMPT_CHUNK_SIZE):
                prompts.extend(chunk)
        if not prompts:
            return []
        return self.aux_detector.detect(image, prompts)

    def run(self, image: Image.Image):
        style = self.style_model.predict_top1(image)
        style_label = style["style"] if style["prob"] >= TAU_STYLE else "uncertain"

        # 입체파/추상화 계열은 종교·신화 도상학적 주제가 있을 수 없으므로, Detector/Grounding
        # DINO/Subject classifier/사전 조회를 전부 생략하고 Style(+주제 없음)만 돌려준다.
        if style_label in NON_ICONOGRAPHIC_STYLES:
            return {
                "caption_mode": "STYLE_ONLY",
                "style": {"label": style_label, "prob": style["prob"]},
                "subject": None,
                "objects": [],
            }

        yolo_boxes = self.detector.detect(image) if self.detector else []
        object_score_vector = (
            self.detector.class_score_vector(yolo_boxes, self.deart_classes)
            if self.detector and self.deart_classes else np.zeros(70, dtype=np.float32)
        )

        subject_result = None
        predicted_subject_id, predicted_subject_code = None, None
        caption_mode = "STYLE_ONLY"
        if self.classifier is not None:
            subject_result = self.classifier.predict(
                image, style_top1=style["style"], style_prob=style["prob"],
                object_score_vector=object_score_vector,
            )
            if not subject_result["abstain"]:
                predicted_subject_id = subject_result["top1"]["subject_id"]
                predicted_subject_code = self.dictionary.subject_code_for_id(predicted_subject_id)
                caption_mode = "STYLE_AND_ICONOGRAPHY"

        # 주제를 찾지 못한 경우(abstain) — 풍경화/초상화/정물화 등 애초에 도상학적 단서를
        # 해석할 대상이 없으므로, 객체 탐지/사전 조회 없이 Style(+주제 없음)만 보여준다.
        object_entries = []
        subject_desc = None
        if caption_mode == "STYLE_AND_ICONOGRAPHY":
            aux_boxes = self._maybe_run_aux_detector(image, predicted_subject_id, yolo_boxes)
            displayed = self._select_displayed_objects(yolo_boxes, aux_boxes, predicted_subject_code)

            # plan §4 설명 행 선택 규칙으로 각 표시 객체에 사전 설명을 붙인다
            for i, b in enumerate(displayed, start=1):
                entry = {"index": i, "name": b["class"], "score": b["score"], "bbox": b["bbox"]}
                row = self.dictionary.lookup_object(b["class"], predicted_subject_code, style_label)
                if row is not None:
                    entry["meaning"] = row.get("Possible meaning / context")
                    entry["caution"] = row.get("Conditions & cautions")
                object_entries.append(entry)

            subject_row = self.dictionary.lookup_subject(predicted_subject_code)
            if subject_row is not None:
                subject_desc = subject_row.get("Description")

        return {
            "caption_mode": caption_mode,
            "style": {"label": style_label, "prob": style["prob"]},
            "subject": None if subject_result is None else {
                "top1": subject_result["top1"],
                "top3": subject_result["top3"],
                "abstain": subject_result["abstain"],
                "description": subject_desc,
            },
            "objects": object_entries,
        }


def visualize(image: Image.Image, result: dict, out_path: Path):
    """plan §4, §9 웹 출력(왼쪽 bbox 이미지 / 오른쪽 Style·Subject·객체 패널)을 하나의 그림으로 재현."""
    fig, (ax_img, ax_text) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.2, 1]})

    boxed = [o for o in result["objects"] if not o.get("name_only")]
    vis = draw_boxes(image, [{"class": o["name"], "score": o["score"], "bbox": o["bbox"]} for o in boxed])
    ax_img.imshow(vis); ax_img.axis("off")

    lines = [f"Style: {result['style']['label']} ({result['style']['prob']:.2f})", ""]
    if result["subject"] is None:
        lines.append("Subject classifier: 체크포인트 없음 (학습 전)")
    elif result["caption_mode"] == "STYLE_ONLY":
        lines.append("No iconographic subject identified")
    else:
        t1 = result["subject"]["top1"]
        lines.append(f"Subject: {t1['subject_id']} ({t1['score']:.2f})")
        if result["subject"]["description"]:
            lines.append(result["subject"]["description"][:160])
        lines.append("")
        lines.append("Top-3:")
        for s in result["subject"]["top3"]:
            lines.append(f"  - {s['subject_id']}: {s['score']:.2f}")

    lines.append("")
    lines.append("Objects:")
    for o in result["objects"]:
        tag = f"{o['index']}. {o['name']}" if not o.get("name_only") else f"- {o['name']} (이름만)"
        lines.append(tag)
        if o.get("meaning"):
            lines.append(f"    {o['meaning'][:120]}")

    ax_text.axis("off")
    ax_text.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=10, wrap=True, family="monospace")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    print("시각화 저장:", out_path)
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="도상학 파이프라인 전체 실행 데모 (style + detector + subject + 사전)")
    ap.add_argument("--image", type=Path, required=True)
    args = ap.parse_args()

    pipeline = IconographyPipeline()
    image = Image.open(args.image)
    result = pipeline.run(image)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    visualize(image, result, args.image.parent / f"{args.image.stem}_pipeline_vis.png")
