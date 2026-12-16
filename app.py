"""Small local web app for detecting visible vehicle damage in a photo."""

from __future__ import annotations

from functools import lru_cache

import gradio as gr
from huggingface_hub import hf_hub_download
from PIL import Image
from ultralytics import YOLO

MODEL_REPO = "abdullahg7/AUTOPS-yolo_models"
MODEL_FILE = "V3.0.8.4.226/best.pt"
IMAGE_SIZE = 736

@lru_cache(maxsize=1)
def load_model() -> YOLO:
    """Download the public model once, cache it locally, and load it."""
    model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    return YOLO(model_path)


def inspect_vehicle(image: Image.Image | None, confidence: float):
    """Return an annotated image plus a simple, serializable damage report."""
    if image is None:
        raise gr.Error("Please upload a vehicle photo first.")

    image = image.convert("RGB")
    result = load_model().predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=float(confidence),
        verbose=False,
    )[0]

    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            detections.append(
                {
                    "damage": result.names[class_id].replace("_", " "),
                    "confidence": round(float(box.conf.item()), 3),
                    "box_xyxy": [round(float(value), 1) for value in box.xyxy[0].tolist()],
                }
            )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    report = {
        "damage_found": bool(detections),
        "count": len(detections),
        "detections": detections,
        "note": "Prototype result only; do not use as an insurance or safety decision.",
    }
    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1]
    return Image.fromarray(annotated_rgb), report


with gr.Blocks(title="Image Gobbler — Vehicle Damage Detector") as demo:
    gr.Markdown(
        "# Image Gobbler\n"
        "Upload a clear vehicle photo to locate **dents, scratches, cracks, shattered "
        "glass, broken lamps, and flat tyres**. The first run downloads the free "
        "open-source model (about 24 MB)."
    )
    with gr.Row():
        image_input = gr.Image(type="pil", label="Vehicle photo")
        annotated_output = gr.Image(type="pil", label="Detected damage")
    confidence_input = gr.Slider(
        minimum=0.1,
        maximum=0.9,
        value=0.25,
        step=0.05,
        label="Minimum confidence",
    )
    inspect_button = gr.Button("Inspect vehicle", variant="primary")
    report_output = gr.JSON(label="Damage report")
    inspect_button.click(
        inspect_vehicle,
        inputs=[image_input, confidence_input],
        outputs=[annotated_output, report_output],
    )
    gr.Markdown(
        "Best results come from close, well-lit photos. Subtle dents, scratches, and "
        "cracks are the hardest classes and can be missed."
    )


if __name__ == "__main__":
    demo.launch()

