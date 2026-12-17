# Image Gobbler

A small Python web app that detects and highlights visible vehicle damage in an uploaded photo.

It runs locally with the public Hugging Face model [`abdullahg7/AUTOPS-yolo_models`](https://huggingface.co/abdullahg7/AUTOPS-yolo_models), a YOLO segmentation model fine-tuned on CarDD. It recognizes dents, scratches, cracks, shattered glass (including windscreens), broken lamps, and flat tyres.

No paid API key or Hugging Face account is required. On the first run, the app downloads roughly 24 MB of model weights and caches them on your computer.

## Run it

Python 3.10–3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open the local URL printed in the terminal (normally `http://127.0.0.1:7860`), upload a clear photo, and click **Inspect vehicle**.

## How it works

1. `huggingface_hub` downloads the free model weights from Hugging Face.
2. Ultralytics YOLO finds and segments each suspected damaged region.
3. Gradio displays the annotated photo and a JSON report with labels, confidence scores, and bounding boxes.

The model was trained at 736 px, so the app uses that inference size. The confidence slider defaults to 0.25; raising it reduces false alarms but may hide subtle damage.

## Important limitations

This is a prototype, not a roadworthiness, repair-cost, or insurance assessment tool. Lighting, reflections, dirt, camera angle, and unseen vehicle types can cause false positives or missed damage. Published results are strongest for shattered glass, broken lamps, and flat tyres, and weaker for dents, scratches, and cracks. Always have safety-critical damage inspected by a qualified person.

The model and Ultralytics code are AGPL-3.0 licensed. Review that license before distributing or using this in a closed-source/commercial product. The CarDD dataset has separate research-use terms.

## Good next steps

- Collect representative photos from the vehicles, lighting, and phone cameras you expect.
- Record misses and false alarms instead of treating confidence as calibrated probability.
- Fine-tune on your own labeled examples once the prototype proves useful.
- Add vehicle-part detection if you want reports such as “dent on front-left door.”

<img width="1857" height="872" alt="image" src="https://github.com/user-attachments/assets/18928fb0-f08b-4f98-9717-b16bf320e3fe" />

