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
    AUX_PROMPT_CHUNK_SIZE, AUX_VERIFY_BOX_THRESHOLD, MAX_DISPLAYED_OBJECTS,
    ICONOGRAPHIC_DISPLAY_BONUS, DEDUP_IOU_THRESHOLD, TAU_STYLE, NON_ICONOGRAPHIC_STYLES,
    ENABLE_DINO_VERIFICATION,
)
from dictionary import get_dictionary
from detector.infer_yolo import YoloDetector, draw_boxes
from detector.grounding_dino import GroundingDinoDetector
from subject_classifier.infer import SubjectClassifierInfer

# 전체 파이프라인: 이미지 -> style(화풍 모델) + detector + subject classifier -> 사전 조회 -> 웹 출력 구조 (plan 전체)
#
# 2026-12 개편: Grounding DINO를 "주 분류기"가 아니라 YOLO(1차 탐지/classifier feature)를 보조하는
# 두 가지 역할로 한정한다.
#   ① 검증 패스(_verify_subject): classifier가 고른 top1~3 subject 각각에 대해, 사전에 정의된
#      식별 단서(Subject_Dictionary의 Visual cues 또는 C3a prompt)가 YOLO나 DINO(높은 threshold)로
#      하나도 확인되지 않으면 그 subject를 기각하고 다음 순위로 내려간다 — E6 기권 재현율이
#      낮았던 "애매한 장면도 자신 있게 1위를 찍어버리는" 문제에 대한 직접적 보정.
#   ② 추가 탐지 패스(_maybe_run_aux_detector, 기존과 동일): 검증을 통과한 subject가 확정된 뒤,
#      설명용 표시 객체를 보강한다 — 분류 결과에는 영향을 주지 않는다.


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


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

    # ---- 객체 표시 규칙 (2026-12 개정: source 통합 top-N 랭킹, 상한 MAX_DISPLAYED_OBJECTS) ----
    def _dedup_boxes(self, boxes, iou_threshold=DEDUP_IOU_THRESHOLD):
        """YOLO와 DINO가 같은 물체를 서로 다른 이름으로 중복 탐지했을 때 하나만 남긴다.
        source 우선순위: yolo(학습된 DEArt 분류) > dino_verify(검증으로 확인된 단서) > dino_aux(설명 보강)."""
        priority = {"yolo": 0, "dino_verify": 1, "dino_aux": 2}
        ordered = sorted(boxes, key=lambda b: priority.get(b["source"], 9))
        kept = []
        for b in ordered:
            if any(_iou(b["bbox"], k["bbox"]) >= iou_threshold for k in kept):
                continue
            kept.append(b)
        return kept

    def _select_displayed_objects(self, yolo_boxes, aux_boxes, verify_boxes, predicted_subject_code):
        visual_cues = set(self.dictionary.visual_cues_for_subject(predicted_subject_code)) if predicted_subject_code else set()

        candidates = []
        for b in yolo_boxes:
            qualifies = b["class"] in visual_cues or self.dictionary.is_strong_symbol(b["class"])
            candidates.append({**b, "source": "yolo", "qualifies": qualifies})
        for b in verify_boxes:  # 검증 패스에서 이미 "이 subject의 단서"로 확인된 박스 — 항상 자격 있음
            candidates.append({**b, "source": "dino_verify", "qualifies": True})
        for b in aux_boxes:
            qualifies = self.dictionary.auxiliary_object_code(b["class"]) is not None
            candidates.append({**b, "source": "dino_aux", "qualifies": qualifies})

        candidates = self._dedup_boxes(candidates)

        # Top 방식: 도상학적으로 의미가 확인된 객체(YOLO 탐지 / 검증 통과)에 가산점을 줘서,
        # 같은 점수대라도 DINO 단독 탐지 객체보다 먼저 보이게 한다.
        def ranked_score(b):
            bonus = ICONOGRAPHIC_DISPLAY_BONUS if b["source"] in ("yolo", "dino_verify") else 0.0
            return b["score"] + bonus

        qualified = [b for b in candidates if b["qualifies"]]
        pool = qualified if qualified else candidates  # 규칙 5: 비지 않게 — 자격 있는 게 없으면 전체 후보에서 상위만
        pool = sorted(pool, key=lambda b: -ranked_score(b))[:MAX_DISPLAYED_OBJECTS]

        shown = []
        for b in pool:
            entry = dict(b)
            if not qualified:
                entry["name_only"] = True
            shown.append(entry)
        return shown

    def _subject_prompts(self, subject_id):
        prompt_str = self.dictionary.subject_prompt(subject_id)
        if not prompt_str:
            return []
        return [p.strip() for p in prompt_str.split(".") if p.strip()]

    def _verify_subject(self, image, subject_id, subject_code, yolo_boxes):
        """2026-12 신규: classifier가 고른 subject가 실제 식별 단서로 뒷받침되는지 확인한다.

        반환: (verified, verify_boxes)
          - verified=True  : 단서를 찾음 (YOLO 직접 매칭 또는 DINO 검증 패스 탐지)
          - verified=False : 단서가 정의돼 있는데 하나도 못 찾음 -> 호출부에서 이 subject를 기각
          - verified=None  : Subject_Dictionary/C3a에 이 subject의 단서 자체가 정의돼 있지 않음
                              (검증 불가 — 기각하지 않고 그대로 통과시킨다, false negative 방지)
        """
        visual_cues = set(self.dictionary.visual_cues_for_subject(subject_code)) if subject_code else set()
        matched_yolo = [b for b in yolo_boxes if b["class"] in visual_cues]
        if matched_yolo:
            return True, []  # YOLO가 이미 찾은 박스 — display에는 yolo source로 이미 포함되므로 중복 추가 안 함

        prompts = self._subject_prompts(subject_id)
        if not visual_cues and not prompts:
            return None, []  # 이 subject는 애초에 검증할 단서 정의가 없음

        if not prompts:
            return False, []  # 단서(visual_cues)는 정의돼 있는데 YOLO가 못 찾았고 DINO 프롬프트도 없음

        verify_boxes = self.aux_detector.detect(image, prompts, box_threshold=AUX_VERIFY_BOX_THRESHOLD)
        return (True, verify_boxes) if verify_boxes else (False, [])

    def _maybe_run_aux_detector(self, image, predicted_subject_id, yolo_boxes):
        prompts = []
        # 조건 ①: 예측 subject에 DEArt 밖 단서가 있을 때
        if predicted_subject_id:
            prompts = self._subject_prompts(predicted_subject_id)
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
        verify_boxes = []
        if self.classifier is not None:
            subject_result = self.classifier.predict(
                image, style_top1=style["style"], style_prob=style["prob"],
                object_score_vector=object_score_vector,
            )
            if not subject_result["abstain"]:
                if ENABLE_DINO_VERIFICATION:
                    # 검증 패스: top1 -> top2 -> top3 순서로, 정의된 식별 단서가 하나라도 확인되는
                    # 첫 candidate를 채택한다. 셋 다 기각되면 abstain으로 전환한다 (E6 재현율 보정 시도
                    # — 단, 2026-12 평가에서 fp 급증 회귀가 발견돼 ENABLE_DINO_VERIFICATION으로
                    # on/off 가능하게 해둠. 원인 분리 전까지는 기본 False 권장).
                    accepted, accepted_verify_boxes = None, []
                    for cand in subject_result["top3"]:
                        code = self.dictionary.subject_code_for_id(cand["subject_id"])
                        verified, vb = self._verify_subject(image, cand["subject_id"], code, yolo_boxes)
                        if verified is not False:  # True(확인됨) 또는 None(검증 불가 단서 없음) -> 수용
                            accepted, accepted_verify_boxes = cand, vb
                            break
                    if accepted is None:
                        subject_result = {**subject_result, "abstain": True}
                    else:
                        if accepted["subject_id"] != subject_result["top1"]["subject_id"]:
                            subject_result = {**subject_result, "top1": accepted}
                        predicted_subject_id = accepted["subject_id"]
                        predicted_subject_code = self.dictionary.subject_code_for_id(predicted_subject_id)
                        caption_mode = "STYLE_AND_ICONOGRAPHY"
                        verify_boxes = accepted_verify_boxes
                else:
                    # 검증 끔 — 분류기 top1을 그대로 쓴다 (2026-12 이전 동작)
                    predicted_subject_id = subject_result["top1"]["subject_id"]
                    predicted_subject_code = self.dictionary.subject_code_for_id(predicted_subject_id)
                    caption_mode = "STYLE_AND_ICONOGRAPHY"

        # 주제를 찾지 못한 경우(abstain) — 풍경화/초상화/정물화 등 애초에 도상학적 단서를
        # 해석할 대상이 없으므로, 객체 탐지/사전 조회 없이 Style(+주제 없음)만 보여준다.
        object_entries = []
        subject_desc = None
        if caption_mode == "STYLE_AND_ICONOGRAPHY":
            aux_boxes = self._maybe_run_aux_detector(image, predicted_subject_id, yolo_boxes)
            displayed = self._select_displayed_objects(yolo_boxes, aux_boxes, verify_boxes, predicted_subject_code)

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
