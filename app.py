from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
import time

app = Flask(__name__)

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "yolov8m.pt"

# Higher confidence reduces many false positives.
CONFIDENCE_THRESHOLD = 0.60

# IoU used internally by YOLO NMS.
IOU_THRESHOLD = 0.50

# Larger image size can improve small-object detection.
IMAGE_SIZE = 960

# Maximum objects returned from a frame.
MAX_DETECTIONS = 50

model = None


# ============================================================
# MODEL
# ============================================================

def get_model():
    global model

    if model is None:
        print(f"Loading AI model: {MODEL_NAME}")

        model = YOLO(MODEL_NAME)

        print("AI model loaded successfully.")

    return model


# ============================================================
# HOME
# ============================================================

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


# ============================================================
# DETECTION
# ============================================================

@app.route("/detect", methods=["POST"])
def detect():

    if "frame" not in request.files:
        return jsonify({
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
                "error": "Invalid image"
            }), 400

        h, w = frame.shape[:2]

        detector = get_model()

        start_time = time.time()

        results = detector.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            imgsz=IMAGE_SIZE,
            max_det=MAX_DETECTIONS,
            verbose=False,
            agnostic_nms=False
        )

        inference_time = time.time() - start_time

        detections = []

        for result in results:

            names = result.names

            if result.boxes is None:
                continue

            for box in result.boxes:

                conf = float(box.conf[0])

                cls_id = int(box.cls[0])

                if cls_id not in names:
                    continue

                class_name = names[cls_id]

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Clamp coordinates.
                x1 = max(0, min(x1, w))
                y1 = max(0, min(y1, h))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))

                box_width = x2 - x1
                box_height = y2 - y1

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                # Normalized coordinates for browser.
                nx1 = x1 / w
                ny1 = y1 / h
                nx2 = x2 / w
                ny2 = y2 / h

                # Determine horizontal position.
                center_ratio = center_x / w

                if center_ratio < 0.33:
                    position = "left"

                elif center_ratio > 0.66:
                    position = "right"

                else:
                    position = "center"

                # Approximate distance using bounding-box height.
                # This is NOT true depth estimation.
                height_ratio = box_height / h

                if height_ratio > 0.65:
                    distance = "very close"

                elif height_ratio > 0.40:
                    distance = "close"

                elif height_ratio > 0.20:
                    distance = "moderate distance"

                else:
                    distance = "farther away"

                detections.append({
                    "class": class_name,
                    "confidence": round(conf, 4),

                    "confidence_percent": round(
                        conf * 100, 1
                    ),

                    "box": [
                        round(nx1, 5),
                        round(ny1, 5),
                        round(nx2, 5),
                        round(ny2, 5)
                    ],

                    "position": position,

                    "distance": distance,

                    "center": [
                        round(center_x / w, 5),
                        round(center_y / h, 5)
                    ]
                })

        # Sort highest confidence first.
        detections.sort(
            key=lambda d: d["confidence"],
            reverse=True
        )

        return jsonify({
            "success": True,
            "detections": detections,
            "inference_ms": round(
                inference_time * 1000,
                1
            ),
            "image_width": w,
            "image_height": h,
            "model": MODEL_NAME
        })

    except Exception as exc:

        print("Detection error:", exc)

        return jsonify({
            "success": False,
            "error": str(exc)
        }), 500


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "online",
        "model": MODEL_NAME
    })


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("VAISHU AI VISION ASSISTANT")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Confidence: {CONFIDENCE_THRESHOLD}")
    print(f"Image size: {IMAGE_SIZE}")
    print("Opening:")
    print("http://127.0.0.1:5000")
    print("=" * 60)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
