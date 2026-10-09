"""
Vaishu AI Vision Assistant
Clean two-file Flask + browser implementation.

Run:
    pip install flask ultralytics opencv-python numpy reportlab
    python app.py

Then open (camera only works on localhost or https):
    http://127.0.0.1:5000

Folder layout:
    app.py
    templates/index.html
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import cv2
import numpy as np
from flask import Flask, jsonify, make_response, render_template, request
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATABASE = BASE_DIR / "vaishu_memory.db"
TRAINING_DIR = BASE_DIR / "vaishu_training"
TRAINING_IMAGES_DIR = TRAINING_DIR / "images"
TRAINING_CROPS_DIR = TRAINING_DIR / "crops"
TRAINING_LABELS_DIR = TRAINING_DIR / "labels"
TRAINING_CLASSES_FILE = TRAINING_DIR / "classes.json"

# yolo11s is ~2-3x faster than yolo11m on CPU. A faster model means more
# frames per second, which matters more for steady detection than the small
# accuracy gain of "m". Set VAISHU_MODEL=yolo11m.pt if you have a GPU.
MODEL_NAME = os.getenv("VAISHU_MODEL", "yolo11s.pt")
CONFIDENCE_THRESHOLD = float(os.getenv("VAISHU_CONFIDENCE", "0.30"))   # lowest score shown at all
ANNOUNCE_CONFIDENCE = float(os.getenv("VAISHU_ANNOUNCE", "0.45"))      # best score needed to say it confidently
IOU_THRESHOLD = 0.45            # YOLO non-max suppression
TRACK_IOU = 0.20                # overlap needed to continue a track
IMAGE_SIZE = 640
MAX_DETECTIONS = 30
TRACK_TIMEOUT_SECONDS = 4.0   # slow servers/phones send ~1-3 frames per second
STABLE_FRAMES_REQUIRED = 2
SCENE_ENABLED = os.getenv("VAISHU_SCENE", "1") == "1"
SCENE_MODEL_NAME = os.getenv("VAISHU_SCENE_MODEL", "yolov8s-worldv2.pt")   # "x" is ~10x slower on CPU
SCENE_ANALYSIS_INTERVAL = float(os.getenv("VAISHU_SCENE_INTERVAL", "3.0"))
SCENE_CONFIDENCE = float(os.getenv("VAISHU_SCENE_CONFIDENCE", "0.12"))
VERTICAL_FOV_DEG = float(os.getenv("VAISHU_VERTICAL_FOV_DEG", "60"))
STANDARD_DOOR_HEIGHT_M = float(os.getenv("VAISHU_DOOR_HEIGHT_M", "2.0"))
SCENE_CLASSES = [
    "wall", "interior wall", "exterior wall", "door", "open doorway",
    "closed door", "window", "floor", "ceiling", "stairs", "staircase",
    "hallway", "corridor", "entrance", "road", "sidewalk", "pavement",
    "grass", "vegetation", "dirt", "sand", "water", "snow", "sky",
    "building", "curb", "pole", "fence", "railing", "obstacle"
]

for folder in (
    TRAINING_DIR,
    TRAINING_IMAGES_DIR,
    TRAINING_CROPS_DIR,
    TRAINING_LABELS_DIR,
):
    folder.mkdir(parents=True, exist_ok=True)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

model: YOLO | None = None
scene_model: YOLO | None = None
scene_model_failed = False
model_lock = threading.Lock()
scene_model_lock = threading.Lock()
inference_lock = threading.Lock()        # YOLO predict is not thread-safe
scene_inference_lock = threading.Lock()
training_lock = threading.Lock()
training_status = {
    "running": False,
    "message": "Training has not started.",
    "started_at": None,
    "finished_at": None,
    "error": None,
}
runtime_sessions: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DATABASE), check_same_thread=False, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database() -> None:
    conn = get_db()
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE,
            permanent INTEGER DEFAULT 0,
            created_at TEXT,
            last_seen TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_name TEXT,
            object_name TEXT,
            color TEXT,
            position TEXT,
            distance TEXT,
            size TEXT,
            description TEXT,
            first_seen TEXT,
            last_seen TEXT,
            observations INTEGER DEFAULT 1,
            UNIQUE(user_name, object_name, position)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_name TEXT,
            started_at TEXT,
            ended_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS learned_labels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_name TEXT,
            original_class TEXT,
            learned_label TEXT,
            color TEXT,
            description TEXT,
            created_at TEXT,
            last_seen TEXT,
            observations INTEGER DEFAULT 1,
            UNIQUE(user_name, original_class, learned_label)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS detection_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_name TEXT,
            track_id TEXT,
            object_name TEXT,
            original_class TEXT,
            confidence REAL,
            color TEXT,
            size TEXT,
            position TEXT,
            distance TEXT,
            description TEXT,
            event_type TEXT,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS training_examples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_name TEXT,
            track_id TEXT,
            original_class TEXT,
            learned_label TEXT,
            image_path TEXT,
            crop_path TEXT,
            label_path TEXT,
            confidence REAL,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


initialize_database()


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def clean_user(value: Any) -> str:
    name = str(value or "Guest").strip()
    return name[:80] or "Guest"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_filename(value: Any) -> str:
    value = re.sub(r"[^a-zA-Z0-9_\- ]+", "", str(value).strip())
    value = value.replace(" ", "_")
    return (value or "unknown")[:80]


def get_model() -> YOLO:
    global model
    if model is None:
        with model_lock:
            if model is None:
                print(f"Loading Vaishu vision model: {MODEL_NAME}")
                model = YOLO(MODEL_NAME)
                print("Vision model ready.")
    return model


def get_scene_model() -> YOLO:
    """Load an open-vocabulary model used for walls, doors and scene structure."""
    global scene_model
    if scene_model is None:
        with scene_model_lock:
            if scene_model is None:
                print(f"Loading Vaishu scene model: {SCENE_MODEL_NAME}")
                loaded = YOLO(SCENE_MODEL_NAME)
                loaded.set_classes(SCENE_CLASSES)
                scene_model = loaded
                print("Scene model ready.")
    return scene_model


def new_scene_state() -> dict[str, Any]:
    return {
        "last_analysis": 0.0,
        "last_result": None,
        "running": False,
    }


def get_runtime_session(user_name: str) -> dict[str, Any]:
    if user_name not in runtime_sessions:
        reset_runtime_session(user_name)
    return runtime_sessions[user_name]


def reset_runtime_session(user_name: str) -> None:
    runtime_sessions[user_name] = {
        "tracks": {},
        "created_at": time.time(),
        "new_detections_count": 0,
        "learned_this_session": 0,
        "scene": new_scene_state(),
    }


# ---------------------------------------------------------------------------
# Vision helpers
# ---------------------------------------------------------------------------

def calculate_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    intersection = iw * ih

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def find_matching_track(
    session: dict[str, Any],
    detection_box: list[float],
    class_name: str,
    used: set[str],
) -> str | None:
    best_id = None
    best_score = 0.0
    current = time.time()

    for track_id, track in session["tracks"].items():
        if track_id in used:
            continue  # one detection per track per frame
        if current - track["last_seen_timestamp"] > TRACK_TIMEOUT_SECONDS:
            continue
        if track["original_class"] != class_name:
            continue

        score = match_score(track["box_pixels"], detection_box)
        if score > best_score:
            best_score = score
            best_id = track_id

    return best_id


def match_score(a: list[float], b: list[float]) -> float:
    """How likely two boxes are the same object across frames.

    Overlap (IoU) works when the camera is still. When the phone moves or the
    frame rate is low, boxes jump and stop overlapping, so we also accept boxes
    whose centres are close relative to the object's size.
    """
    iou = calculate_iou(a, b)
    if iou >= TRACK_IOU:
        return iou
    acx, acy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bcx, bcy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 1.0)
    distance = ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5 / size
    if distance < 1.0:   # moved less than about one object-width since the last frame
        return TRACK_IOU * (1 - distance) * 0.99   # always ranks below a real overlap
    return 0.0


def estimate_color(frame: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> str:
    try:
        h, w = frame.shape[:2]
        # Use the centre 60% of the box so the background contributes less.
        bw, bh = x2 - x1, y2 - y1
        x1, x2 = x1 + bw * 0.2, x2 - bw * 0.2
        y1, y2 = y1 + bh * 0.2, y2 - bh * 0.2
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return "unknown color"

        crop = cv2.resize(crop, (1, 1), interpolation=cv2.INTER_AREA)
        b, g, r = [int(v) for v in crop[0, 0]]

        if r > 180 and g > 180 and b > 180:
            return "white/light"
        if r < 60 and g < 60 and b < 60:
            return "black/dark"
        if r > g * 1.35 and r > b * 1.35:
            return "red"
        if g > r * 1.25 and g > b * 1.20:
            return "green"
        if b > r * 1.25 and b > g * 1.15:
            return "blue"
        if r > 140 and g > 90 and b < 80:
            return "yellow/orange"
        if r > 100 and b > 100 and g < 100:
            return "purple"
        if abs(r - g) < 25 and abs(g - b) < 25:
            return "gray"
        return "mixed color"
    except Exception:
        return "unknown color"


def estimate_size(box_width: float, box_height: float, image_width: int, image_height: int) -> str:
    area = image_width * image_height
    if area <= 0:
        return "unknown size"

    ratio = (box_width * box_height) / area
    if ratio > 0.45:
        return "large"
    if ratio > 0.20:
        return "medium-large"
    if ratio > 0.08:
        return "medium"
    if ratio > 0.025:
        return "small"
    return "very small"


def determine_position(center_x: float, width: int) -> str:
    if width <= 0:
        return "in the camera view"
    ratio = center_x / width
    if ratio < 0.25:
        return "far left of the camera view"
    if ratio < 0.42:
        return "left of the camera view"
    if ratio <= 0.58:
        return "directly in front of the camera"
    if ratio <= 0.75:
        return "right of the camera view"
    return "far right of the camera view"


def determine_vertical_position(center_y: float, height: int) -> str:
    if height <= 0:
        return "in the camera view"
    ratio = center_y / height
    if ratio < 0.33:
        return "upper part of the camera view"
    if ratio <= 0.66:
        return "middle of the camera view"
    return "lower part of the camera view"


def estimate_distance(box_height: float, image_height: int) -> str:
    if image_height <= 0:
        return "unknown distance"
    ratio = box_height / image_height
    if ratio > 0.65:
        return "very close"
    if ratio > 0.42:
        return "close"
    if ratio > 0.20:
        return "moderate distance"
    return "farther away"


# ---------------------------------------------------------------------------
# Scene / navigation analysis
# ---------------------------------------------------------------------------

def estimate_metric_distance_from_known_height(
    pixel_height: float,
    image_height: int,
    real_height_m: float = STANDARD_DOOR_HEIGHT_M,
) -> float | None:
    """Approximate distance from a known-size object using a pinhole camera model.

    This is only a visual estimate. Accuracy depends heavily on the camera's
    vertical field of view and the actual object height.
    """
    if pixel_height <= 1 or image_height <= 0 or real_height_m <= 0:
        return None
    f_pixels = image_height / (2.0 * np.tan(np.deg2rad(VERTICAL_FOV_DEG / 2.0)))
    distance_m = (real_height_m * f_pixels) / pixel_height
    if not np.isfinite(distance_m) or distance_m <= 0:
        return None
    return float(distance_m)


def scene_distance(box_height: float, image_height: int, label: str) -> tuple[str, float | None]:
    relative = estimate_distance(box_height, image_height)
    if label in {"door", "closed door", "open doorway", "entrance"}:
        meters = estimate_metric_distance_from_known_height(
            box_height, image_height, STANDARD_DOOR_HEIGHT_M
        )
        if meters is not None:
            return f"about {meters:.1f} meters (estimated)", round(meters, 2)
    return relative, None


def bottom_region_terrain(frame: np.ndarray) -> str:
    """Fallback terrain estimate when the scene model does not find terrain."""
    try:
        h, w = frame.shape[:2]
        crop = frame[int(h * 0.55):h, int(w * 0.15):int(w * 0.85)]
        if crop.size == 0:
            return "unknown"
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mean_h, mean_s, mean_v = hsv.reshape(-1, 3).mean(axis=0)
        if mean_s > 75 and 25 <= mean_h <= 95:
            return "grass/vegetation"
        if mean_s > 45 and (8 <= mean_h <= 35):
            return "dirt/sand"
        if mean_s < 45 and 60 <= mean_v <= 190:
            return "paved surface/road"
        return "unknown"
    except Exception:
        return "unknown"


def classify_weather(frame: np.ndarray, outdoor: bool, sky_seen: bool) -> tuple[str, str]:
    """Visual-only weather estimate; never claims certainty from one frame."""
    if not outdoor:
        return "indoor", "Weather not applicable indoors."

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    h, w = gray.shape[:2]
    sky = gray[:max(1, int(h * 0.45)), :] if sky_seen else gray
    sky_brightness = float(np.mean(sky))
    sky_contrast = float(np.std(sky))

    edges = cv2.Canny(gray, 80, 180)
    vertical_edges = float(np.mean(edges[:, max(0, int(w * 0.1)):int(w * 0.9)] > 0))
    if sky_seen and brightness < 105 and vertical_edges > 0.055 and contrast < 70:
        return "possibly rainy", "Rain is a visual estimate from the current frame."
    if sky_seen and sky_brightness > 165 and sky_contrast > 35:
        return "sunny/bright", "Visual estimate based on brightness and sky contrast."
    if sky_seen and sky_brightness < 125:
        return "cloudy/overcast", "Visual estimate based on low sky brightness."
    if brightness > 145:
        return "bright daylight", "Visual estimate based on scene brightness."
    return "cloudy/uncertain", "Weather is a visual estimate from one frame."


def day_night(frame: np.ndarray) -> str:
    return "daytime" if float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))) > 75 else "night/dark"


def fallback_scene(frame: np.ndarray, note: str) -> dict[str, Any]:
    """Cheap brightness/colour-based scene estimate used when the scene model
    is disabled or cannot be loaded."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    environment = "outdoor (visual estimate)" if float(np.mean(gray)) > 135 else "indoor/uncertain"
    weather, weather_note = classify_weather(frame, environment.startswith("outdoor"), False)
    terrain = bottom_region_terrain(frame)
    if terrain == "unknown" and environment.startswith("indoor"):
        terrain = "indoor surface"
    return {
        "environment": environment,
        "day_night": day_night(frame),
        "weather": weather,
        "weather_note": weather_note,
        "terrain": terrain,
        "structural_detections": [],
        "front_obstacles": [],
        "alerts": [],
        "navigation": "",
        "description": f"Scene estimate: {environment}, terrain {terrain}.",
        "scene_model_available": False,
        "note": note,
        "timestamp": now_iso(),
    }


def analyze_scene(frame: np.ndarray) -> dict[str, Any]:
    """Detect structural objects and summarize indoor/outdoor conditions."""
    height, width = frame.shape[:2]
    detector = get_scene_model()
    with scene_inference_lock:
        results = detector.predict(
            source=frame,
            conf=SCENE_CONFIDENCE,
            iou=0.35,
            imgsz=IMAGE_SIZE,
            max_det=25,
            verbose=False,
            device="cpu",
        )

    category_map = {
        "interior wall": "wall", "exterior wall": "wall",
        "open doorway": "door", "closed door": "door",
        "staircase": "stairs", "corridor": "hallway",
        "pavement": "road", "vegetation": "grass",
    }

    structural: list[dict[str, Any]] = []
    for result in results:
        if result.boxes is None:
            continue
        names = result.names
        for box in result.boxes:
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            label = str(names[class_id]).lower()
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            x1, y1 = max(0, min(x1, width)), max(0, min(y1, height))
            x2, y2 = max(0, min(x2, width)), max(0, min(y2, height))
            if x2 <= x1 or y2 <= y1:
                continue
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            box_height = y2 - y1
            distance, distance_m = scene_distance(box_height, height, label)
            structural.append({
                "class": label,
                "display_class": category_map.get(label, label),
                "confidence": round(confidence, 3),
                "confidence_percent": round(confidence * 100, 1),
                "position": determine_position(center_x, width),
                "vertical_position": determine_vertical_position(center_y, height),
                "distance": distance,
                "distance_m": distance_m,
                "box": [
                    round(x1 / width, 5), round(y1 / height, 5),
                    round(x2 / width, 5), round(y2 / height, 5),
                ],
            })

    # Use the collapsed categories so "closed door", "interior wall" etc. count.
    labels = {item["display_class"] for item in structural}
    indoor = bool(labels & {"wall", "ceiling", "hallway", "floor", "door", "window"}) and "sky" not in labels
    outdoor = bool(labels & {"sky", "road", "sidewalk", "grass", "dirt", "sand", "water", "snow", "building"})
    if indoor and not outdoor:
        environment = "indoor"
    elif outdoor and not indoor:
        environment = "outdoor"
    elif indoor and outdoor:
        environment = "indoor/outdoor transition"
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        environment = "outdoor (visual estimate)" if float(np.mean(gray)) > 135 else "indoor/uncertain"

    weather, weather_note = classify_weather(frame, "outdoor" in environment, "sky" in labels)

    terrain_priority = ["road", "sidewalk", "grass", "dirt", "sand", "water", "snow", "stairs", "floor"]
    terrain = next((x for x in terrain_priority if x in labels), None)
    if terrain is None:
        terrain = bottom_region_terrain(frame)
    if terrain == "unknown" and environment.startswith("indoor"):
        terrain = "indoor surface"

    structural.sort(key=lambda x: x["confidence"], reverse=True)
    obstacles = [x for x in structural if x["display_class"] in {"wall", "door", "entrance", "stairs", "curb", "pole", "fence", "railing", "obstacle"}]
    front_obstacles = [
        x for x in obstacles
        if x["position"] in {"directly in front of the camera", "left of the camera view", "right of the camera view"}
    ]
    front_obstacles.sort(key=lambda x: (0 if x["position"] == "directly in front of the camera" else 1, -x["confidence"]))

    alerts = [f"{item['display_class']} {item['position']}, {item['distance']}" for item in front_obstacles[:3]]

    if front_obstacles:
        lead = front_obstacles[0]
        navigation = f"Caution: {lead['display_class']} {lead['position']}, {lead['distance']}."
    else:
        navigation = f"Scene: {environment}, terrain {terrain}."

    article = "an" if environment[:1] in "aeiou" else "a"
    description_parts = [f"I see {article} {environment} scene."]
    if weather != "indoor":
        description_parts.append(f"It appears to be {weather}.")
    description_parts.append(f"The terrain is {terrain}.")
    if front_obstacles:
        lead_parts = [f"{item['display_class']} {item['position']}, {item['distance']}" for item in front_obstacles[:3]]
        description_parts.append("In front of you: " + "; ".join(lead_parts) + ".")
    elif structural:
        important = [f"{item['display_class']} {item['position']}" for item in structural[:4]]
        description_parts.append("I also detect " + ", ".join(important) + ".")

    return {
        "environment": environment,
        "day_night": day_night(frame),
        "weather": weather,
        "weather_note": weather_note,
        "terrain": terrain,
        "structural_detections": structural,
        "front_obstacles": front_obstacles,
        "alerts": alerts,
        "navigation": navigation,
        "description": " ".join(description_parts),
        "scene_model_available": True,
        "timestamp": now_iso(),
    }


def _scene_worker(scene: dict[str, Any], frame: np.ndarray) -> None:
    """Runs in a background thread so the big scene model never blocks /detect."""
    global scene_model_failed
    try:
        try:
            get_scene_model()
        except Exception as exc:
            scene_model_failed = True
            app.logger.warning(
                "Scene model %s could not be loaded (%s). Using the simple scene estimate. "
                "YOLO-World needs CLIP: pip install git+https://github.com/ultralytics/CLIP.git",
                SCENE_MODEL_NAME, exc,
            )
            scene["last_result"] = fallback_scene(frame, "Scene model unavailable.")
            return
        scene["last_result"] = analyze_scene(frame)
    except Exception as exc:
        app.logger.exception("Scene analysis error")
        scene["last_result"] = fallback_scene(frame, f"Scene analysis error: {exc}")
    finally:
        scene["running"] = False


def get_cached_scene_analysis(session: dict[str, Any], frame: np.ndarray) -> dict[str, Any]:
    now = time.time()
    scene = session.setdefault("scene", new_scene_state())
    due = scene["last_result"] is None or now - scene["last_analysis"] >= SCENE_ANALYSIS_INTERVAL

    if not SCENE_ENABLED or scene_model_failed:
        if due:
            scene["last_result"] = fallback_scene(frame, "Scene model disabled.")
            scene["last_analysis"] = now
        return scene["last_result"]

    if due and not scene["running"]:
        scene["running"] = True
        scene["last_analysis"] = now
        threading.Thread(target=_scene_worker, args=(scene, frame.copy()), daemon=True).start()

    if scene["last_result"] is None:
        # First analysis still running: return a quick estimate meanwhile.
        result = fallback_scene(frame, "Scene model is loading…")
        result["description"] = ""
        return result
    return scene["last_result"]


# ---------------------------------------------------------------------------
# Memory and logs
# ---------------------------------------------------------------------------

def learn_object(
    user_name: str,
    object_name: str,
    color: str,
    position: str,
    distance: str,
    size: str,
    description: str,
) -> bool:
    stamp = now_iso()
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT id FROM memories
        WHERE user_name = ? AND object_name = ? AND position = ?
    """, (user_name, object_name, position))
    existing = cur.fetchone()

    if existing:
        cur.execute("""
            UPDATE memories
            SET color=?, distance=?, size=?, description=?,
                last_seen=?, observations=observations+1
            WHERE id=?
        """, (color, distance, size, description, stamp, existing["id"]))
        is_new = False
    else:
        cur.execute("""
            INSERT INTO memories
            (user_name, object_name, color, position, distance, size,
             description, first_seen, last_seen)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_name, object_name, color, position, distance, size,
            description, stamp, stamp
        ))
        is_new = True

    conn.commit()
    conn.close()
    return is_new


def save_detection_log(
    user_name: str,
    track_id: str,
    object_name: str,
    original_class: str,
    confidence: float,
    color: str,
    size: str,
    position: str,
    distance: str,
    description: str,
    event_type: str,
) -> str:
    stamp = now_iso()
    conn = get_db()
    conn.execute("""
        INSERT INTO detection_logs
        (user_name, track_id, object_name, original_class, confidence,
         color, size, position, distance, description, event_type, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_name, track_id, object_name, original_class, confidence,
        color, size, position, distance, description, event_type, stamp
    ))
    conn.commit()
    conn.close()
    return stamp


def count_rows(table: str, user_name: str) -> int:
    conn = get_db()
    row = conn.execute(
        f"SELECT COUNT(*) AS count FROM {table} WHERE user_name=?",  # table is a fixed internal name
        (user_name,),
    ).fetchone()
    conn.close()
    return int(row["count"])


def get_memory_count(user_name: str) -> int:
    return count_rows("memories", user_name)


def get_learned_label_count(user_name: str) -> int:
    return count_rows("learned_labels", user_name)


def get_total_learned_count(user_name: str) -> int:
    return get_memory_count(user_name) + get_learned_label_count(user_name)


def get_training_example_count(user_name: str) -> int:
    return count_rows("training_examples", user_name)


def get_known_environment(user_name: str) -> list[dict[str, Any]]:
    conn = get_db()
    rows = conn.execute("""
        SELECT object_name, color, position, distance, size,
               description, observations
        FROM memories
        WHERE user_name=?
        ORDER BY observations DESC, last_seen DESC
    """, (user_name,)).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_learned_labels(user_name: str) -> list[dict[str, Any]]:
    conn = get_db()
    rows = conn.execute("""
        SELECT id, original_class, learned_label, color, description,
               created_at, last_seen, observations
        FROM learned_labels
        WHERE user_name=?
        ORDER BY last_seen DESC
    """, (user_name,)).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_custom_labels(user_name: str) -> dict[str, str]:
    """All custom labels for a user in ONE query (was one query per box per frame)."""
    conn = get_db()
    rows = conn.execute("""
        SELECT original_class, learned_label FROM learned_labels
        WHERE user_name=?
        ORDER BY observations ASC, last_seen ASC
    """, (user_name,)).fetchall()
    conn.close()
    # Later rows (most observed / most recent) win.
    return {row["original_class"]: row["learned_label"] for row in rows}


def get_detection_logs(user_name: str) -> list[dict[str, Any]]:
    conn = get_db()
    rows = conn.execute("""
        SELECT id, track_id, object_name, original_class, confidence,
               color, size, position, distance, description,
               event_type, created_at
        FROM detection_logs
        WHERE user_name=?
        ORDER BY id DESC
    """, (user_name,)).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_training_examples(user_name: str) -> list[dict[str, Any]]:
    conn = get_db()
    rows = conn.execute("""
        SELECT id, track_id, original_class, learned_label,
               image_path, crop_path, label_path, confidence, created_at
        FROM training_examples
        WHERE user_name=?
        ORDER BY id DESC
    """, (user_name,)).fetchall()
    conn.close()
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Training dataset helpers
# ---------------------------------------------------------------------------

def load_training_classes() -> dict[str, int]:
    if not TRAINING_CLASSES_FILE.exists():
        return {}
    try:
        with TRAINING_CLASSES_FILE.open("r", encoding="utf-8") as f:
            return {k: int(v) for k, v in json.load(f).items()}
    except Exception:
        return {}


def save_training_classes(classes: dict[str, int]) -> None:
    with TRAINING_CLASSES_FILE.open("w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)


def get_training_class_id(label: str) -> int:
    label = label.strip()
    classes = load_training_classes()
    if label in classes:
        return classes[label]

    next_id = max(classes.values(), default=-1) + 1
    classes[label] = next_id
    save_training_classes(classes)
    return next_id


def save_training_example(
    user_name: str,
    track_id: str,
    label: str,
    original_class: str,
    frame: np.ndarray,
    box_pixels: list[float],
    confidence: float,
) -> dict[str, Any]:
    try:
        x1, y1, x2, y2 = [int(round(v)) for v in box_pixels]
        height, width = frame.shape[:2]
        x1, y1 = max(0, min(x1, width - 1)), max(0, min(y1, height - 1))
        x2, y2 = max(x1 + 1, min(x2, width)), max(y1 + 1, min(y2, height))

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return {"success": False, "error": "Object crop is empty."}

        unique_id = uuid.uuid4().hex[:12]
        safe_label = safe_filename(label)

        frame_path = TRAINING_IMAGES_DIR / f"{safe_label}_{unique_id}.jpg"
        crop_path = TRAINING_CROPS_DIR / f"{safe_label}_{unique_id}_crop.jpg"
        label_path = TRAINING_LABELS_DIR / f"{safe_label}_{unique_id}.txt"

        cv2.imwrite(str(frame_path), frame)
        cv2.imwrite(str(crop_path), crop)

        # YOLO label for the FULL frame using the object's real box, so the
        # model can learn where the object is (not just "the whole image").
        class_id = get_training_class_id(label)
        xc = ((x1 + x2) / 2) / width
        yc = ((y1 + y2) / 2) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        label_path.write_text(
            f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n",
            encoding="utf-8",
        )

        conn = get_db()
        conn.execute("""
            INSERT INTO training_examples
            (user_name, track_id, original_class, learned_label,
             image_path, crop_path, label_path, confidence, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_name, track_id, original_class, label,
            str(frame_path), str(crop_path), str(label_path),
            float(confidence), now_iso()
        ))
        conn.commit()
        conn.close()

        return {"success": True, "class_id": class_id}
    except Exception as exc:
        app.logger.exception("Training example error")
        return {"success": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# Routes: session / memory
# ---------------------------------------------------------------------------

@app.post("/session")
def create_session():
    data = request.get_json(silent=True) or {}
    user_name = clean_user(data.get("name"))
    permanent = bool(data.get("permanent", False))
    stamp = now_iso()

    reset_runtime_session(user_name)

    conn = get_db()
    conn.execute("""
        INSERT INTO users(name, permanent, created_at, last_seen)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(name) DO UPDATE SET
            permanent=excluded.permanent,
            last_seen=excluded.last_seen
    """, (user_name, int(permanent), stamp, stamp))
    conn.execute(
        "INSERT INTO sessions(user_name, started_at) VALUES (?, ?)",
        (user_name, stamp),
    )
    conn.commit()
    conn.close()

    return jsonify({
        "success": True,
        "user": user_name,
        "permanent": permanent,
        "known_objects": get_memory_count(user_name),
        "learned_labels": get_learned_label_count(user_name),
        "total_learned": get_total_learned_count(user_name),
        "training_examples": get_training_example_count(user_name),
        "message": "New vision session started.",
    })


@app.post("/reset-session")
def reset_session():
    data = request.get_json(silent=True) or {}
    user_name = clean_user(data.get("user"))
    reset_runtime_session(user_name)
    return jsonify({
        "success": True,
        "message": "Current detection session reset. Saved memories remain.",
        "new_detections": 0,
        "learned_this_session": 0,
    })


@app.get("/environment")
def environment():
    user_name = clean_user(request.args.get("user"))
    return jsonify({
        "success": True,
        "user": user_name,
        "known_objects": get_known_environment(user_name),
        "learned_labels": get_learned_labels(user_name),
        "memory_count": get_memory_count(user_name),
        "learned_count": get_total_learned_count(user_name),
        "training_examples": get_training_example_count(user_name),
    })


@app.get("/logs")
def logs():
    user_name = clean_user(request.args.get("user"))
    return jsonify({
        "success": True,
        "user": user_name,
        "logs": get_detection_logs(user_name)[:500],
    })


@app.get("/training-examples")
def training_examples():
    user_name = clean_user(request.args.get("user"))
    examples = get_training_examples(user_name)
    # Don't send server file paths to the browser.
    public = [
        {k: v for k, v in ex.items() if k not in ("image_path", "crop_path", "label_path")}
        for ex in examples
    ]
    return jsonify({
        "success": True,
        "user": user_name,
        "count": len(public),
        "examples": public,
    })


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

@app.post("/detect")
def detect():
    if "frame" not in request.files:
        return jsonify({"success": False, "error": "No frame supplied."}), 400

    user_name = clean_user(request.form.get("user"))

    try:
        raw = request.files["frame"].read()
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"success": False, "error": "Invalid image."}), 400

        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            return jsonify({"success": False, "error": "Invalid frame dimensions."}), 400

        detector = get_model()
        start = time.perf_counter()
        with inference_lock:
            results = detector.predict(
                source=frame,
                conf=CONFIDENCE_THRESHOLD,
                iou=IOU_THRESHOLD,
                imgsz=IMAGE_SIZE,
                max_det=MAX_DETECTIONS,
                verbose=False,
                device="cpu",
            )
        inference_ms = (time.perf_counter() - start) * 1000

        session = get_runtime_session(user_name)
        scene_analysis = get_cached_scene_analysis(session, frame) or {}
        custom_labels = get_custom_labels(user_name)
        detections: list[dict[str, Any]] = []
        newly_announced: list[dict[str, Any]] = []
        needs_label: list[dict[str, Any]] = []
        used_tracks: set[str] = set()
        now_timestamp = time.time()

        for result in results:
            if result.boxes is None:
                continue

            names = result.names

            for box in result.boxes:
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                original_class = str(names[class_id])

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1 = max(0, min(x1, width)), max(0, min(y1, height))
                x2, y2 = max(0, min(x2, width)), max(0, min(y2, height))
                if x2 <= x1 or y2 <= y1:
                    continue

                box_pixels = [x1, y1, x2, y2]
                box_width, box_height = x2 - x1, y2 - y1
                center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2

                position = determine_position(center_x, width)
                vertical = determine_vertical_position(center_y, height)
                distance = estimate_distance(box_height, height)
                size = estimate_size(box_width, box_height, width, height)
                color = estimate_color(frame, x1, y1, x2, y2)

                custom_label = custom_labels.get(original_class)
                object_name = custom_label or original_class

                track_id = find_matching_track(session, box_pixels, original_class, used_tracks)

                if track_id is None:
                    track_id = f"{safe_filename(user_name)}_{uuid.uuid4().hex[:8]}"
                    session["tracks"][track_id] = {
                        "track_id": track_id,
                        "original_class": original_class,
                        "object_name": object_name,
                        "box_pixels": box_pixels,
                        "first_seen_timestamp": now_timestamp,
                        "last_seen_timestamp": now_timestamp,
                        "stable_frames": 1,
                        "announced": False,
                        "needs_label": confidence < ANNOUNCE_CONFIDENCE,
                        "manual_label": custom_label,
                        "color": color,
                        "position": position,
                        "vertical_position": vertical,
                        "distance": distance,
                        "size": size,
                        "last_confidence": confidence,
                        "best_confidence": confidence,
                    }
                else:
                    track = session["tracks"][track_id]
                    track.update({
                        "box_pixels": box_pixels,
                        "last_seen_timestamp": now_timestamp,
                        "stable_frames": track["stable_frames"] + 1,
                        "color": color,
                        "position": position,
                        "vertical_position": vertical,
                        "distance": distance,
                        "size": size,
                        "last_confidence": confidence,
                        "best_confidence": max(track.get("best_confidence", 0.0), confidence),
                    })
                    if custom_label and not track.get("manual_label"):
                        track["object_name"] = custom_label
                        track["manual_label"] = custom_label
                    object_name = track["object_name"]

                used_tracks.add(track_id)
                track = session["tracks"][track_id]

                if track["announced"]:
                    if track["needs_label"]:
                        detection_state = "needs_label"
                        box_state = "unknown"
                    else:
                        detection_state = "already_detected"
                        box_state = "detected"
                elif track["stable_frames"] >= STABLE_FRAMES_REQUIRED:
                    # Announce every stable object. Uncertain ones are said as
                    # "possibly ..." and stay yellow so the user can confirm them.
                    uncertain = track["best_confidence"] < ANNOUNCE_CONFIDENCE
                    detection_state = "needs_label" if uncertain else "new"
                    box_state = "unknown" if uncertain else "new"

                    description = f"{color} {object_name}, {size}, {position}, {distance}"
                    is_new_memory = learn_object(
                        user_name, object_name, color, position,
                        distance, size, description
                    )
                    stamp = save_detection_log(
                        user_name, track_id, object_name, original_class,
                        confidence, color, size, position, distance,
                        description, "NEW_DETECTION"
                    )

                    track["announced"] = True
                    track["needs_label"] = uncertain
                    session["new_detections_count"] += 1

                    newly_announced.append({
                        "track_id": track_id,
                        "name": object_name,
                        "original_class": original_class,
                        "confidence": round(confidence, 3),
                        "confidence_percent": round(confidence * 100, 1),
                        "color": color,
                        "size": size,
                        "position": position,
                        "vertical_position": vertical,
                        "distance": distance,
                        "message": (
                            f"Possibly {object_name}, {position}, {distance}. Tap its yellow box to confirm."
                            if uncertain else
                            f"I detected {object_name}. It is {position}, {distance}."
                        ),
                        "timestamp": stamp,
                        "is_new_memory": is_new_memory,
                    })
                else:
                    detection_state = "stabilizing"
                    box_state = "new"

                if detection_state == "needs_label":
                    needs_label.append({
                        "track_id": track_id,
                        "suggested_label": original_class,
                        "confidence": round(confidence * 100, 1),
                        "color": color,
                        "position": position,
                        "distance": distance,
                        "box": [
                            round(x1 / width, 5), round(y1 / height, 5),
                            round(x2 / width, 5), round(y2 / height, 5),
                        ],
                        "message": "I need a name for this object.",
                    })

                description = (
                    f"{color} {object_name}, {size}, {position}, "
                    f"{vertical}, {distance}"
                )

                detections.append({
                    "track_id": track_id,
                    "class": object_name,
                    "original_class": original_class,
                    "confidence": round(confidence, 3),
                    "confidence_percent": round(confidence * 100, 1),
                    "color": color,
                    "size": size,
                    "position": position,
                    "vertical_position": vertical,
                    "distance": distance,
                    "description": description,
                    "state": detection_state,
                    "box_state": box_state,
                    "announced": track["announced"],
                    "needs_label": track["needs_label"],
                    "box": [
                        round(x1 / width, 5), round(y1 / height, 5),
                        round(x2 / width, 5), round(y2 / height, 5),
                    ],
                    "center": [
                        round(center_x / width, 5),
                        round(center_y / height, 5),
                    ],
                })

        # Remove expired tracks.
        expired = [
            track_id
            for track_id, track in session["tracks"].items()
            if now_timestamp - track["last_seen_timestamp"] > TRACK_TIMEOUT_SECONDS
        ]
        for track_id in expired:
            del session["tracks"][track_id]

        detections.sort(key=lambda item: item["confidence"], reverse=True)

        if newly_announced:
            if len(newly_announced) == 1:
                navigation = (
                    f"{newly_announced[0]['message']} "
                    "Detection logged. Moving to the next object."
                )
            else:
                names = ", ".join(item["name"] for item in newly_announced)
                navigation = (
                    f"I found {len(newly_announced)} new objects: {names}. "
                    "They have been logged. Moving to the next object."
                )
        elif needs_label:
            navigation = "I found an object that needs your label. Select it to teach me."
        elif detections:
            navigation = "Known objects remain visible. Looking for the next new object."
        else:
            navigation = "No new objects detected. Scanning the camera view."

        scene_navigation = scene_analysis.get("navigation") or ""

        return jsonify({
            "success": True,
            "user": user_name,
            "detections": detections,
            "new_detections": newly_announced,
            "needs_label": needs_label,
            "new_detections_count": session["new_detections_count"],
            "learned_this_session": session["learned_this_session"],
            "inference_ms": round(inference_ms, 1),
            "memory_count": get_memory_count(user_name),
            "learned_labels": get_learned_label_count(user_name),
            "total_learned": get_total_learned_count(user_name),
            "training_examples": get_training_example_count(user_name),
            "active_tracks": len(session["tracks"]),
            "navigation": f"{scene_navigation} {navigation}".strip(),
            "voice": " ".join(item["message"] for item in newly_announced) or scene_analysis.get("description") or navigation,
            "scene_description": scene_analysis.get("description", ""),
            "scene": scene_analysis,
            "environment": scene_analysis.get("environment"),
            "day_night": scene_analysis.get("day_night"),
            "weather": scene_analysis.get("weather"),
            "terrain": scene_analysis.get("terrain"),
            "front_obstacles": scene_analysis.get("front_obstacles", []),
            "model": MODEL_NAME,
            "scene_model": SCENE_MODEL_NAME if scene_analysis.get("scene_model_available") else None,
            "timestamp": now_iso(),
        })
    except Exception as exc:
        app.logger.exception("Detection error")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.post("/describe")
def describe():
    data = request.get_json(silent=True) or {}
    detections = data.get("detections") or []

    if not detections:
        description = "I do not currently see any detected objects."
    else:
        counts: dict[str, int] = {}
        for det in detections:
            name = det.get("class", "unknown object")
            counts[name] = counts.get(name, 0) + 1

        summary = ", ".join(f"{count} {name}" for name, count in counts.items())
        detail = ". ".join(
            f"{det.get('class', 'object')} is {det.get('position', 'in view')}, "
            f"{det.get('distance', 'at an unknown distance')}"
            for det in detections
        )
        description = f"I currently see {summary}. {detail}."

    return jsonify({"success": True, "description": description, "count": len(detections)})


# ---------------------------------------------------------------------------
# Manual learning
# ---------------------------------------------------------------------------

@app.post("/learn-label")
def learn_label():
    frame = None

    if request.is_json:
        data = request.get_json(silent=True) or {}
        user_name = clean_user(data.get("user"))
        track_id = data.get("track_id")
        label = str(data.get("label") or "").strip()
    else:
        user_name = clean_user(request.form.get("user"))
        track_id = request.form.get("track_id")
        label = str(request.form.get("label") or "").strip()

        if "frame" in request.files:
            raw = request.files["frame"].read()
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    if not label:
        return jsonify({"success": False, "error": "Please provide a label."}), 400
    if len(label) > 100:
        return jsonify({"success": False, "error": "Label is too long."}), 400

    session = get_runtime_session(user_name)
    track = session["tracks"].get(track_id)
    if not track:
        return jsonify({
            "success": False,
            "error": "That object is no longer being tracked. Point the camera at it and try again.",
        }), 404

    original_class = track["original_class"]
    stamp = now_iso()
    description = (
        f"{track['color']} {label}, {track['size']}, "
        f"{track['position']}, {track['distance']}"
    )

    conn = get_db()
    existing = conn.execute("""
        SELECT id FROM learned_labels
        WHERE user_name=? AND original_class=? AND learned_label=?
    """, (user_name, original_class, label)).fetchone()

    if existing:
        conn.execute("""
            UPDATE learned_labels
            SET color=?, description=?, last_seen=?, observations=observations+1
            WHERE id=?
        """, (track["color"], description, stamp, existing["id"]))
    else:
        conn.execute("""
            INSERT INTO learned_labels
            (user_name, original_class, learned_label, color, description,
             created_at, last_seen)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            user_name, original_class, label, track["color"],
            description, stamp, stamp
        ))
    conn.commit()
    conn.close()

    track.update({
        "object_name": label,
        "manual_label": label,
        "needs_label": False,
        "announced": True,
    })

    learn_object(
        user_name, label, track["color"], track["position"],
        track["distance"], track["size"], description
    )
    save_detection_log(
        user_name, track_id, label, original_class, 1.0,
        track["color"], track["size"], track["position"],
        track["distance"], description, "MANUAL_LABEL"
    )

    training_result = {"success": False, "error": "No camera frame supplied."}
    if frame is not None:
        training_result = save_training_example(
            user_name,
            track_id,
            label,
            original_class,
            frame,
            track["box_pixels"],
            track.get("last_confidence", 1.0),
        )

    session["learned_this_session"] += 1

    return jsonify({
        "success": True,
        "track_id": track_id,
        "label": label,
        "original_class": original_class,
        "message": f"Learned this object as {label}.",
        "memory_count": get_memory_count(user_name),
        "learned_labels": get_learned_label_count(user_name),
        "total_learned": get_total_learned_count(user_name),
        "learned_this_session": session["learned_this_session"],
        "training_examples": get_training_example_count(user_name),
        "training_saved": training_result.get("success", False),
        "training": training_result,
    })


@app.post("/delete-learned-label")
def delete_learned_label():
    data = request.get_json(silent=True) or {}
    user_name = clean_user(data.get("user"))
    label_id = data.get("id")

    conn = get_db()
    cur = conn.execute(
        "DELETE FROM learned_labels WHERE id=? AND user_name=?",
        (label_id, user_name),
    )
    deleted = cur.rowcount
    conn.commit()
    conn.close()

    return jsonify({
        "success": deleted > 0,
        "message": "Learned label deleted." if deleted else "Learned label not found.",
        "total_learned": get_total_learned_count(user_name),
    })


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@app.get("/training-status")
def get_training_status():
    return jsonify({"success": True, **training_status})


@app.post("/train")
def train_model():
    global training_status

    if training_status["running"]:
        return jsonify({
            "success": False,
            "error": "Training is already running.",
        }), 409

    data = request.get_json(silent=True) or {}
    user_name = clean_user(data.get("user"))

    try:
        epochs = max(1, min(int(data.get("epochs", 20)), 100))
    except Exception:
        epochs = 20

    examples = get_training_examples(user_name)
    if not examples:
        return jsonify({
            "success": False,
            "error": "No training examples yet. Teach Vaishu at least one object first.",
            "training_examples": 0,
        }), 400

    training_status = {
        "running": True,
        "message": f"Training started using {len(examples)} examples.",
        "started_at": now_iso(),
        "finished_at": None,
        "error": None,
    }

    thread = threading.Thread(
        target=run_training,
        args=(user_name, epochs),
        daemon=True,
    )
    thread.start()

    return jsonify({
        "success": True,
        "message": "Training started in the background.",
        "training_examples": len(examples),
        "epochs": epochs,
    })


def run_training(user_name: str, epochs: int) -> None:
    global training_status

    with training_lock:
        try:
            examples = get_training_examples(user_name)
            classes = load_training_classes()
            if not examples or not classes:
                raise RuntimeError("No usable training examples or classes found.")

            dataset_root = TRAINING_DIR / "dataset"
            shutil.rmtree(dataset_root, ignore_errors=True)   # start clean each time
            train_images = dataset_root / "images" / "train"
            train_labels = dataset_root / "labels" / "train"
            train_images.mkdir(parents=True, exist_ok=True)
            train_labels.mkdir(parents=True, exist_ok=True)

            valid_examples = 0
            for example in examples:
                # Train on the full frame + the real box (saved in label_path).
                image_path = Path(example["image_path"])
                label_path = Path(example["label_path"])
                if not image_path.exists() or not label_path.exists():
                    continue
                if example["learned_label"] not in classes:
                    continue

                shutil.copy2(image_path, train_images / image_path.name)
                shutil.copy2(label_path, train_labels / (image_path.stem + ".txt"))
                valid_examples += 1

            if valid_examples == 0:
                raise RuntimeError("No valid training images found.")

            names = ["class"] * (max(classes.values()) + 1)
            for name, class_id in classes.items():
                names[int(class_id)] = name

            yaml_path = dataset_root / "data.yaml"
            yaml_lines = [
                f"path: {json.dumps(str(dataset_root.resolve()))}",
                "train: images/train",
                "val: images/train",
                f"nc: {len(names)}",
                "names:",
            ]
            for index, name in enumerate(names):
                yaml_lines.append(f"  {index}: {json.dumps(str(name))}")
            yaml_path.write_text("\n".join(yaml_lines), encoding="utf-8")

            training_status["message"] = (
                f"Training YOLO model with {valid_examples} examples..."
            )

            training_model = YOLO(MODEL_NAME)
            training_model.train(
                data=str(yaml_path),
                epochs=epochs,
                imgsz=IMAGE_SIZE,
                project=str(TRAINING_DIR),
                name="vaishu_custom_model",
                exist_ok=True,
                verbose=True,
            )

            best_model = TRAINING_DIR / "vaishu_custom_model" / "weights" / "best.pt"
            if best_model.exists():
                training_status["message"] = f"Training complete. Model saved at {best_model}"
            else:
                training_status["message"] = (
                    "Training completed, but best.pt was not found."
                )

            training_status["running"] = False
            training_status["finished_at"] = now_iso()

        except Exception as exc:
            app.logger.exception("Training error")
            training_status["running"] = False
            training_status["error"] = str(exc)
            training_status["message"] = "Training failed."
            training_status["finished_at"] = now_iso()


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

def export_response(content: Any, content_type: str, filename: str):
    response = make_response(content)
    response.headers["Content-Type"] = content_type
    response.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


def csv_safe(value: Any) -> Any:
    # Stop spreadsheet formula injection (e.g. a label of "=HYPERLINK(...)").
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


@app.get("/download-logs/csv")
def download_csv():
    user_name = clean_user(request.args.get("user"))
    logs = get_detection_logs(user_name)
    fields = [
        "id", "track_id", "object_name", "original_class", "confidence",
        "color", "size", "position", "distance", "description",
        "event_type", "created_at",
    ]

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for entry in logs:
        writer.writerow({k: csv_safe(entry.get(k)) for k in fields})
    return export_response(output.getvalue(), "text/csv", "vaishu_detection_logs.csv")


@app.get("/download-logs/json")
def download_json():
    user_name = clean_user(request.args.get("user"))
    return export_response(
        json.dumps(get_detection_logs(user_name), indent=2),
        "application/json",
        "vaishu_detection_logs.json",
    )


@app.get("/download-logs/txt")
def download_txt():
    user_name = clean_user(request.args.get("user"))
    logs = get_detection_logs(user_name)

    lines = [
        "VAISHU AI VISION ASSISTANT",
        f"User: {user_name}",
        "=" * 72,
    ]
    lines.extend(
        f"[{entry['created_at']}] {entry['object_name']} | "
        f"{entry['description']} | {entry['event_type']}"
        for entry in logs
    )
    return export_response("\n".join(lines), "text/plain", "vaishu_detection_logs.txt")


@app.post("/download-pdf")
def download_pdf():
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        data = request.get_json(silent=True) or {}
        user_name = clean_user(data.get("user"))
        # Always build the report from the database, never from browser-sent rows.
        logs = get_detection_logs(user_name)

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=28, leftMargin=28)
        styles = getSampleStyleSheet()
        title = styles["Title"]
        title.alignment = TA_CENTER

        story = [
            Paragraph("Vaishu AI — Detection Report", title),
            Spacer(1, 12),
            # Paragraph parses markup, so user text must be escaped.
            Paragraph(xml_escape(f"User: {user_name}"), styles["Normal"]),
            Paragraph(f"Generated: {now_iso()}", styles["Normal"]),
            Spacer(1, 12),
        ]

        rows = [["Time", "Object", "Confidence", "Position", "Distance"]]
        for item in logs[:100]:
            rows.append([
                str(item.get("created_at", ""))[:19],
                str(item.get("object_name", "")),
                f"{float(item.get('confidence') or 0) * 100:.1f}%",
                str(item.get("position", "")),
                str(item.get("distance", "")),
            ])

        table = Table(rows, repeatRows=1, colWidths=[85, 105, 65, 135, 90])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#f3f4f6")]),
        ]))
        story.append(table)
        doc.build(story)

        return export_response(
            buffer.getvalue(),
            "application/pdf",
            "vaishu_detection_report.pdf",
        )
    except ImportError:
        return jsonify({
            "success": False,
            "error": "PDF export requires reportlab. Install it with: pip install reportlab",
        }), 500
    except Exception as exc:
        app.logger.exception("PDF export error")
        return jsonify({"success": False, "error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Health / home
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return jsonify({
        "success": True,
        "service": "Vaishu AI",
        "model": MODEL_NAME,
        "scene_model": SCENE_MODEL_NAME,
        "scene_enabled": SCENE_ENABLED and not scene_model_failed,
        "model_loaded": model is not None,
        "scene_model_loaded": scene_model is not None,
        "training_running": training_status["running"],
        "timestamp": now_iso(),
    })


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


@app.get("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    print("=" * 68)
    print("VAISHU AI VISION ASSISTANT")
    print(f"Open http://127.0.0.1:{port}")
    print("(Browsers only allow the camera on localhost or https.)")
    print("=" * 68)
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
