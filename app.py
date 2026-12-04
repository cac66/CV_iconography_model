"""Gradio web demo for the ArtInsight iconography pipeline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "iconography_model" / "src"))

import gradio as gr
from PIL import Image, ImageDraw

from pipeline import IconographyPipeline

_MODEL = None  # set externally (e.g. app._MODEL = pipeline) to reuse an already-loaded model


def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = IconographyPipeline()
    return _MODEL


def _draw_boxes(image: Image.Image, objects):
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    for o in objects:
        if o.get("name_only") or "bbox" not in o:
            continue
        x1, y1, x2, y2 = o["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        draw.text((x1 + 2, max(0, y1 - 14)), f"{o['index']}. {o['name']}", fill=(255, 0, 0))
    return img


def _format_text(result: dict) -> str:
    lines = [f"### Style\n{result['style']['label']} ({result['style']['prob']:.2f})"]

    subj = result["subject"]
    if subj is None:
        lines.append("\nSubject classifier checkpoint not found.")
    elif result["caption_mode"] == "STYLE_ONLY":
        lines.append("\nNo iconographic subject identified")
    else:
        t1 = subj["top1"]
        lines.append(f"\n### Subject\n{t1['subject_id']} ({t1['score']:.2f})")
        if subj["description"]:
            lines.append(subj["description"])
        lines.append("\n**Top-3:**")
        for s in subj["top3"]:
            lines.append(f"- {s['subject_id']}: {s['score']:.2f}")

    lines.append("\n### Objects")
    for o in result["objects"]:
        tag = f"{o['index']}. {o['name']}" if not o.get("name_only") else f"- {o['name']} (no description)"
        lines.append(tag)
        if o.get("meaning"):
            lines.append(f"  {o['meaning']}")
    return "\n".join(lines)


def analyze(image: Image.Image):
    result = _get_model().run(image)
    return _draw_boxes(image, result["objects"]), _format_text(result)


demo = gr.Interface(
    fn=analyze,
    inputs=gr.Image(type="pil", label="Upload a painting"),
    outputs=[gr.Image(label="Detected objects"), gr.Markdown(label="Style / Subject / Objects")],
    title="ArtInsight Iconography Model",
    description="Upload a painting to see its style, iconographic subject (top-3), and detected "
                "objects with dictionary descriptions.",
)

if __name__ == "__main__":
    demo.launch()
