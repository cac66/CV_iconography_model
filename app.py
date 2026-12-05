"""Gradio web demo for the ArtInsight iconography pipeline."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "iconography_model" / "src"))

import gradio as gr
from PIL import Image

from pipeline import IconographyPipeline

_MODEL = None  # set externally (e.g. app._MODEL = pipeline) to reuse an already-loaded model


def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = IconographyPipeline()
    return _MODEL


def _style_subject_summary(result: dict) -> str:
    lines = [f"### Style\n{result['style']['label']} ({result['style']['prob']:.2f})"]
    subj = result["subject"]
    if subj is None:
        lines.append("\nSubject classifier checkpoint not found.")
    elif result["caption_mode"] == "STYLE_ONLY":
        lines.append("\nNo iconographic subject identified")
    else:
        t1 = subj["top1"]
        lines.append(f"\n### Subject\n**{t1['subject_id']}** ({t1['score']:.2f})")
        if subj["description"]:
            lines.append(subj["description"])
        lines.append("\n**Top-3:** " + ", ".join(f"{s['subject_id']} ({s['score']:.2f})" for s in subj["top3"]))
    return "\n".join(lines)


def _as_box(bbox):
    """AnnotatedImage는 int 좌표 튜플을 기대함 — pipeline.py는 float를 돌려주므로 반올림해서 맞춤."""
    x1, y1, x2, y2 = bbox
    return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))


def analyze(image: Image.Image, min_score: float):
    if image is None:
        raise gr.Error("Upload a painting first.")
    image = image.convert("RGB")
    result = _get_model().run(image)

    shown = [o for o in result["objects"] if o["score"] >= min_score]
    boxed = [o for o in shown if not o.get("name_only")]
    name_only = [o for o in shown if o.get("name_only")]
    annotations = [(_as_box(o["bbox"]), f"{o['index']}. {o['name']} ({o['score']:.2f})") for o in boxed]

    summary = _style_subject_summary(result)
    summary += f"\n\n### Detected objects\n{len(boxed)} shown as boxes (score >= {min_score:.2f}). Click a box for its description."
    if name_only:
        summary += "\n\nName only (no matching dictionary entry): " + ", ".join(o["name"] for o in name_only)

    raw_json = json.dumps(result, ensure_ascii=False, indent=2, default=str)[:12000]
    return (image, annotations), summary, boxed, "Click a box in the image to see its description.", raw_json


def _resolve_clicked_index(details, evt: gr.SelectData):
    """gradio 버전에 따라 evt.index/evt.value의 형태가 달라질 수 있어서, 여러 방식으로
    클릭된 항목의 인덱스를 알아냄. 끝까지 못 찾으면 None을 돌려줌."""
    if getattr(evt, "selected", True) is False:
        return None

    index = getattr(evt, "index", None)
    if isinstance(index, (list, tuple)):
        index = index[0] if index else None
    if isinstance(index, int) and 0 <= index < len(details):
        return index

    value = getattr(evt, "value", None)
    label = value.get("label") if isinstance(value, dict) else value
    if isinstance(label, (list, tuple)) and len(label) > 1:
        label = label[1]
    if isinstance(label, str):
        for i, d in enumerate(details):
            if label == f"{d['index']}. {d['name']} ({d['score']:.2f})":
                return i
    return None


def on_select(details, evt: gr.SelectData):
    if not details:
        return "Click Analyze first."
    index = _resolve_clicked_index(details, evt)
    if index is None:
        return "Could not identify the selected box -- try clicking directly on a box or its legend entry below the image."
    obj = details[index]
    text = f"### {obj['name']} ({obj['score']:.2f})\n\n"
    text += obj.get("meaning") or "No dictionary description for this object."
    if obj.get("caution"):
        text += f"\n\n_Caution: {obj['caution']}_"
    return text


CUSTOM_CSS = """
.gradio-container {max-width: 1300px !important; margin: auto !important}
"""

with gr.Blocks(title="ArtInsight · Interactive Iconography", css=CUSTOM_CSS) as demo:
    gr.Markdown("# ArtInsight — Interactive Iconography Analysis")
    gr.Markdown("Upload a painting, run the model, then click a detected object box to see its dictionary description.")
    with gr.Row():
        upload = gr.Image(type="pil", label="Upload a painting", sources=["upload"])
        with gr.Column():
            btn = gr.Button("Analyze", variant="primary")
            min_score = gr.Slider(minimum=0.1, maximum=0.95, value=0.3, step=0.05,
                                   label="Minimum score to display an object box")
            summary = gr.Markdown("Results will appear here.")
    with gr.Row():
        annotated = gr.AnnotatedImage(label="Detected objects — click a box", height=560)
        selected = gr.Markdown("Click a box in the image.")
    state = gr.State([])
    with gr.Accordion("Raw model output (debug)", open=False):
        raw_json = gr.Code(language="json", label="Raw output")

    btn.click(analyze, inputs=[upload, min_score], outputs=[annotated, summary, state, selected, raw_json])
    annotated.select(on_select, inputs=[state], outputs=[selected])


if __name__ == "__main__":
    demo.launch()
