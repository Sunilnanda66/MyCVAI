from flask import Flask, render_template, request, jsonify, make_response
from ultralytics import YOLO
import cv2
import numpy as np
import time
from datetime import datetime

app = Flask(__name__)

# ============================================================
# VAISHU CONFIGURATION
# ============================================================

# YOLOv8s is a much better speed/accuracy balance for this app.
MODEL_NAME = "yolov8s.pt"

# Lower than before so small/partially visible objects are not
# discarded too aggressively.
CONFIDENCE_THRESHOLD = 0.45

# NMS IoU.
IOU_THRESHOLD = 0.50

# 640 is much faster than 960.
IMAGE_SIZE = 640

MAX_DETECTIONS = 30

model = None


# ============================================================
# MODEL
# ============================================================

def get_model():

    global model

    if model is None:

        print("=" * 60)
        print("VAISHU: Loading AI vision model...")
        print(f"Model: {MODEL_NAME}")
        print("=" * 60)

        model = YOLO(MODEL_NAME)

        print("VAISHU: AI model ready.")

    return model


# ============================================================
# HOME
# ============================================================

@app.route("/")
def index():

    return render_template("index.html")


# ============================================================
# DETECTION
# ============================================================

@app.route("/detect", methods=["POST"])
def detect():

    if "frame" not in request.files:

        return jsonify({
            "success": False,
            "error": "No frame supplied"
        }), 400

    try:

        data = request.files["frame"].read()

        frame = cv2.imdecode(
            np.frombuffer(data, np.uint8),
            cv2.IMREAD_COLOR
        )

        if frame is None:

            return jsonify({
                "success": False,
                "error": "Invalid image"
            }), 400

        height, width = frame.shape[:2]

        detector = get_model()

        start_time = time.perf_counter()

        results = detector.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            imgsz=IMAGE_SIZE,
            max_det=MAX_DETECTIONS,
            verbose=False,
            device="cpu"
        )

        inference_ms = (
            time.perf_counter() - start_time
        ) * 1000

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            names = result.names

            for box in result.boxes:

                confidence = float(box.conf[0])

                class_id = int(box.cls[0])

                class_name = names[class_id]

                x1, y1, x2, y2 = (
                    box.xyxy[0].tolist()
                )

                # Keep coordinates inside image.
                x1 = max(0, min(x1, width))
                y1 = max(0, min(y1, height))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))

                box_width = x2 - x1
                box_height = y2 - y1

                center_x = (
                    x1 + x2
                ) / 2

                center_y = (
                    y1 + y2
                ) / 2

                # --------------------------------------------
                # LEFT / CENTER / RIGHT
                # --------------------------------------------

                horizontal = center_x / width

                if horizontal < 0.35:

                    position = "left"

                elif horizontal > 0.65:

                    position = "right"

                else:

                    position = "in front of you"

                # --------------------------------------------
                # APPROXIMATE DISTANCE
                # --------------------------------------------

                box_ratio = box_height / height

                if box_ratio > 0.65:

                    distance = "very close"

                elif box_ratio > 0.40:

                    distance = "close"

                elif box_ratio > 0.20:

                    distance = "a moderate distance away"

                else:

                    distance = "farther away"

                detections.append({

                    "class": class_name,

                    "confidence": round(
                        confidence,
                        3
                    ),

                    "confidence_percent": round(
                        confidence * 100,
                        1
                    ),

                    "box": [
                        round(x1 / width, 5),
                        round(y1 / height, 5),
                        round(x2 / width, 5),
                        round(y2 / height, 5)
                    ],

                    "position": position,

                    "distance": distance,

                    "center": [
                        round(
                            center_x / width,
                            5
                        ),
                        round(
                            center_y / height,
                            5
                        )
                    ]
                })

        # Highest confidence first.
        detections.sort(
            key=lambda item:
            item["confidence"],
            reverse=True
        )

        return jsonify({

            "success": True,

            "detections": detections,

            "inference_ms": round(
                inference_ms,
                1
            ),

            "image_width": width,

            "image_height": height,

            "model": MODEL_NAME,

            "timestamp":
                datetime.now().isoformat()

        })

    except Exception as exc:

        print(
            "VAISHU detection error:",
            exc
        )

        return jsonify({

            "success": False,

            "error": str(exc)

        }), 500


# ============================================================
# HEALTH
# ============================================================

@app.route("/health")
def health():

    return jsonify({

        "status": "online",

        "assistant": "Vaishu",

        "model": MODEL_NAME

    })


# ============================================================
# PDF LOG
# ============================================================

@app.route("/download-pdf", methods=["POST"])
def download_pdf():

    try:

        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer
        )
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.enums import TA_CENTER
        from io import BytesIO

        data = request.get_json()

        logs = data.get(
            "logs",
            []
        )

        buffer = BytesIO()

        document = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )

        styles = getSampleStyleSheet()

        title_style = styles["Title"]

        title_style.alignment = TA_CENTER

        story = []

        story.append(
            Paragraph(
                "Vaishu AI Vision Assistant",
                title_style
            )
        )

        story.append(
            Spacer(1, 15)
        )

        story.append(
            Paragraph(
                "Accessibility Detection Report",
                styles["Heading2"]
            )
        )

        story.append(
            Spacer(1, 10)
        )

        for entry in logs:

            safe_text = (
                str(entry)
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )

            story.append(
                Paragraph(
                    safe_text,
                    styles["BodyText"]
                )
            )

            story.append(
                Spacer(1, 6)
            )

        document.build(story)

        buffer.seek(0)

        response = make_response(
            buffer.read()
        )

        response.headers[
            "Content-Type"
        ] = "application/pdf"

        response.headers[
            "Content-Disposition"
        ] = (
            "attachment; "
            "filename=vaishu_detection_log.pdf"
        )

        return response

    except Exception as exc:

        return jsonify({
            "error": str(exc)
        }), 500


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 65)
    print("             VAISHU AI VISION ASSISTANT")
    print("=" * 65)
    print("Model:", MODEL_NAME)
    print("Confidence:", CONFIDENCE_THRESHOLD)
    print("Image size:", IMAGE_SIZE)
    print()
    print("Open:")
    print("http://127.0.0.1:5000")
    print("=" * 65)
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
