
import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import mediapipe as mp
import tensorflow as tf
import joblib

# =========================================================
# PROJECT CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(MODELS_DIR / "hand_sign_classifier.h5")
    )
)

LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"

# =========================================================
# LOAD MODEL
# =========================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not LABEL_ENCODER_PATH.exists():
    raise FileNotFoundError(
        f"Label encoder not found: {LABEL_ENCODER_PATH}\n\n"
        "Download label_encoder.pkl from your Kaggle notebook "
        "and place it inside the models folder."
    )

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False
)

label_encoder = joblib.load(
    str(LABEL_ENCODER_PATH)
)

# Use the actual label mapping saved during training
CLASS_NAMES = label_encoder.classes_.tolist()

print("=" * 50)
print("Hand sign classifier loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Correct class mapping:", CLASS_NAMES)
print("=" * 50)

if model.input_shape[-1] != 63:
    raise ValueError(
        f"Model expects {model.input_shape[-1]} features, not 63."
    )

if model.output_shape[-1] != len(CLASS_NAMES):
    raise ValueError(
        f"Model outputs {model.output_shape[-1]} classes, "
        f"but label encoder has {len(CLASS_NAMES)} classes."
    )

# =========================================================
# MEDIAPIPE SETUP
# Match the training notebook settings
# =========================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

# =========================================================
# PREDICTION FUNCTION
# =========================================================

def detect_signs(image, confidence_threshold):

    if image is None:
        return None, "Please upload or capture an image.", []

    try:
        # Gradio image input is RGB
        image_rgb = np.asarray(image, dtype=np.uint8).copy()

        # OpenCV drawing image
        image_bgr = cv2.cvtColor(
            image_rgb,
            cv2.COLOR_RGB2BGR
        )

        # Detect hand landmarks
        results = hands.process(image_rgb)

        if not results.multi_hand_landmarks:
            return (
                image_rgb,
                "No hand detected. Try a clearer image.",
                []
            )

        # Training notebook uses the FIRST detected hand
        hand_landmarks = results.multi_hand_landmarks[0]

        # Draw detected landmarks
        mp_drawing.draw_landmarks(
            image_bgr,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # =================================================
        # EXTRACT FEATURES
        # Same format as the training notebook:
        # 21 landmarks * (x, y, z) = 63 features
        # No normalization
        # =================================================

        landmark_data = []

        for lm in hand_landmarks.landmark:
            landmark_data.extend([
                lm.x,
                lm.y,
                lm.z
            ])

        input_data = np.asarray(
            landmark_data,
            dtype=np.float32
        ).reshape(1, 63)

        # =================================================
        # PREDICT
        # =================================================

        prediction = model.predict(
            input_data,
            verbose=0
        )

        probabilities = prediction[0]

        # Softmax model output
        predicted_index = int(np.argmax(probabilities))
        predicted_confidence = float(probabilities[predicted_index])

        # Use the saved LabelEncoder mapping
        predicted_sign = label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        # =================================================
        # CONFIDENCE RESULT
        # =================================================

        if predicted_confidence < float(confidence_threshold):

            summary = (
                "⚠️ Low confidence prediction\n"
                f"Best guess: {predicted_sign}\n"
                f"Confidence: {predicted_confidence * 100:.2f}%"
            )

        else:

            summary = (
                f"Predicted Sign: {predicted_sign}\n"
                f"Confidence: {predicted_confidence * 100:.2f}%"
            )

        # =================================================
        # PROBABILITY TABLE
        # =================================================

        detections = []

        for i, probability in enumerate(probabilities):

            class_label = label_encoder.inverse_transform([i])[0]

            detections.append([
                class_label,
                f"{float(probability) * 100:.2f}%"
            ])

        # Sort by highest probability
        detections.sort(
            key=lambda row: float(
                row[1].replace("%", "")
            ),
            reverse=True
        )

        # =================================================
        # ANNOTATED IMAGE
        # =================================================

        annotated_rgb = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2RGB
        )

        return annotated_rgb, summary, detections

    except Exception as e:

        return (
            None,
            f"Prediction error: {str(e)}",
            []
        )

# =========================================================
# GRADIO INTERFACE
# =========================================================

with gr.Blocks(
    title="Sign language Recognition"
) as demo:

    gr.Markdown(
        """
        # Sign Language Recognition

        Upload an image or capture a hand gesture using your webcam.

        The application extracts 21 hand landmarks using MediaPipe
        and classifies the gesture using your trained TensorFlow model.
        """
    )

    with gr.Row():

        # =================================================
        # INPUT
        # =================================================

        with gr.Column():

            input_image = gr.Image(
                label="Input Image / Webcam",
                sources=["upload", "webcam"],
                type="numpy"
            )

            confidence = gr.Slider(
                minimum=0.05,
                maximum=0.95,
                value=0.25,
                step=0.05,
                label="Minimum Confidence"
            )

            detect_button = gr.Button(
                "🔍 Predict Sign",
                variant="primary"
            )

            clear_button = gr.Button("Clear")

        # =================================================
        # OUTPUT
        # =================================================

        with gr.Column():

            output_image = gr.Image(
                label="Detected Hand Landmarks",
                type="numpy"
            )

            output_summary = gr.Textbox(
                label="Prediction",
                lines=3,
                interactive=False
            )

            output_table = gr.Dataframe(
                headers=["Sign", "Probability"],
                datatype=["str", "str"],
                label="Class Probabilities",
                interactive=False
            )

    # =====================================================
    # EVENTS
    # =====================================================

    detect_button.click(
        fn=detect_signs,
        inputs=[input_image, confidence],
        outputs=[
            output_image,
            output_summary,
            output_table
        ]
    )

    clear_button.click(
        fn=lambda: (None, 0.25, None, "", []),
        inputs=[],
        outputs=[
            input_image,
            confidence,
            output_image,
            output_summary,
            output_table
        ]
    )

    # =====================================================
    # FOOTER
    # =====================================================

    gr.Markdown(
        """
        ---
        **Powered by TensorFlow, MediaPipe and Gradio**

        Input: 21 hand landmarks (63 features)

        This application predicts a single sign from an image.
        It does not translate continuous sign-language video
        into sentences.
        """
    )

# =========================================================
# LAUNCH
# =========================================================

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft()
    )
