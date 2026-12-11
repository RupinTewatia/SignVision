# Sign Language Detection — Gradio Interface

## 1. Add your trained model

Copy the trained YOLOv8 weights into:

`models/best.pt`

In your Kaggle notebook, the usual location is:

`/kaggle/working/runs/detect/train/weights/best.pt`

Download `best.pt` from the Kaggle output files, then place it in this project's `models` folder.

## 2. Create and activate a virtual environment (macOS)

```bash
cd sign_language_gradio
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Run the app

```bash
python app.py
```

Open the local Gradio URL printed in the terminal (usually http://127.0.0.1:7860).

## Notes

- The app accepts image uploads and webcam captures.
- It displays YOLO bounding boxes, class names, and confidence scores.
- The model recognizes the five classes: yes, no, hello, iloveyou, thankyou.
- This is image-based detection, not continuous video or sentence translation.
- If your model file has a different name or location, either rename it to `models/best.pt` or set `MODEL_PATH` before launching.
# SignVision
