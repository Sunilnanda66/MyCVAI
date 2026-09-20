from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np

app = Flask(__name__)
MODEL_NAME = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.55
model = None

def get_model():
    global model
    if model is None:
        model = YOLO(MODEL_NAME)
    return model

@app.get("/")
def index():
    return render_template("index.html")

@app.post("/detect")
def detect():
    if "frame" not in request.files:
        return jsonify({"error": "No frame supplied"}), 400
    data = request.files["frame"].read()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid image"}), 400
    try:
        results = get_model().predict(frame, verbose=False, conf=CONFIDENCE_THRESHOLD)
        detections = []
        for r in results:
            h, w = frame.shape[:2]
            for box in r.boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append({
                    "class": r.names[cls_id],
                    "confidence": conf,
                    "box": [x1 / w, y1 / h, x2 / w, y2 / h]
                })
        return jsonify({"detections": detections})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
