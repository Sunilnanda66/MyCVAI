from flask import Flask, render_template, request, jsonify, make_response
from ultralytics import YOLO
import cv2
import numpy as np
import time
import sqlite3
import os
import csv
import json
import io
import uuid
import re
import threading
from datetime import datetime

app = Flask(__name__)

# ============================================================
# VAISHU CONFIGURATION
# ============================================================

MODEL_NAME = "yolov8s.pt"

CONFIDENCE_THRESHOLD = 0.45
ANNOUNCE_CONFIDENCE = 0.55

IOU_THRESHOLD = 0.35
IMAGE_SIZE = 640
MAX_DETECTIONS = 30

TRACK_TIMEOUT_SECONDS = 2.0
STABLE_FRAMES_REQUIRED = 2

DATABASE = "vaishu_memory.db"

# ------------------------------------------------------------
# Training data
#
# Manual labels are saved here as examples.
# These examples can later be used for YOLO fine-tuning.
# ------------------------------------------------------------

TRAINING_DIR = "vaishu_training"

TRAINING_IMAGES_DIR = os.path.join(
    TRAINING_DIR,
    "images"
)

TRAINING_CROPS_DIR = os.path.join(
    TRAINING_DIR,
    "crops"
)

TRAINING_LABELS_DIR = os.path.join(
    TRAINING_DIR,
    "labels"
)

TRAINING_CLASSES_FILE = os.path.join(
    TRAINING_DIR,
    "classes.json"
)

os.makedirs(TRAINING_DIR, exist_ok=True)
os.makedirs(TRAINING_IMAGES_DIR, exist_ok=True)
os.makedirs(TRAINING_CROPS_DIR, exist_ok=True)
os.makedirs(TRAINING_LABELS_DIR, exist_ok=True)


# ============================================================
# GLOBALS
# ============================================================

model = None

model_lock = threading.Lock()

training_lock = threading.Lock()

training_status = {
    "running": False,
    "message": "Training has not started.",
    "started_at": None,
    "finished_at": None,
    "error": None
}

runtime_sessions = {}


# ============================================================
# DATABASE
# ============================================================

def get_db():

    conn = sqlite3.connect(
        DATABASE,
        check_same_thread=False
    )

    conn.row_factory = sqlite3.Row

    return conn


def initialize_database():

    conn = get_db()
    cursor = conn.cursor()

    # --------------------------------------------------------
    # USERS
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            name TEXT UNIQUE,

            permanent INTEGER DEFAULT 0,

            created_at TEXT,

            last_seen TEXT

        )
    """)

    # --------------------------------------------------------
    # MEMORY
    # --------------------------------------------------------

    cursor.execute("""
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

            UNIQUE(
                user_name,
                object_name,
                position
            )

        )
    """)

    # --------------------------------------------------------
    # SESSIONS
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_name TEXT,

            started_at TEXT,

            ended_at TEXT

        )
    """)

    # --------------------------------------------------------
    # SCENE MEMORY
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scene_memory (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_name TEXT,

            scene_key TEXT,

            scene_value TEXT,

            last_seen TEXT,

            observations INTEGER DEFAULT 1,

            UNIQUE(
                user_name,
                scene_key
            )

        )
    """)

    # --------------------------------------------------------
    # LEARNED LABELS
    # --------------------------------------------------------

    cursor.execute("""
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

            UNIQUE(
                user_name,
                original_class,
                learned_label
            )

        )
    """)

    # --------------------------------------------------------
    # DETECTION LOG
    # --------------------------------------------------------

    cursor.execute("""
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

    # --------------------------------------------------------
    # TRAINING EXAMPLES
    #
    # Each manual learning action can create a training example.
    # --------------------------------------------------------

    cursor.execute("""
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


# ============================================================
# MODEL
# ============================================================

def get_model():

    global model

    if model is None:

        with model_lock:

            if model is None:

                print("=" * 65)
                print("VAISHU AI")
                print("Loading vision model...")
                print(f"Model: {MODEL_NAME}")
                print("=" * 65)

                model = YOLO(MODEL_NAME)

                print("VAISHU vision model ready.")

    return model


# ============================================================
# RUNTIME SESSION
# ============================================================

def get_runtime_session(user_name):

    if user_name not in runtime_sessions:

        runtime_sessions[user_name] = {

            "tracks": {},

            "logs": [],

            "created_at":
                datetime.now().isoformat(),

            "new_detections_count":
                0,

            "learned_this_session":
                0,

            "announced_classes":
                set()

        }

    return runtime_sessions[user_name]


def reset_runtime_session(user_name):

    runtime_sessions[user_name] = {

        "tracks": {},

        "logs": [],

        "created_at":
            datetime.now().isoformat(),

        "new_detections_count":
            0,

        "learned_this_session":
            0,

        "announced_classes":
            set()

    }


# ============================================================
# IOU
# ============================================================

def calculate_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)

    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(
        0,
        inter_x2 - inter_x1
    )

    inter_height = max(
        0,
        inter_y2 - inter_y1
    )

    intersection = (
        inter_width *
        inter_height
    )

    area_a = (
        max(0, ax2 - ax1) *
        max(0, ay2 - ay1)
    )

    area_b = (
        max(0, bx2 - bx1) *
        max(0, by2 - by1)
    )

    union = (
        area_a +
        area_b -
        intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# TRACK MATCHING
# ============================================================

def find_matching_track(
    session,
    detection_box,
    class_name
):

    best_track_id = None
    best_iou = 0

    now = time.time()

    for track_id, track in session["tracks"].items():

        if (
            now -
            track["last_seen_timestamp"]
            > TRACK_TIMEOUT_SECONDS
        ):
            continue

        if track["original_class"] != class_name:
            continue

        iou = calculate_iou(
            track["box_pixels"],
            detection_box
        )

        if (
            iou >= IOU_THRESHOLD
            and iou > best_iou
        ):

            best_iou = iou
            best_track_id = track_id

    return best_track_id


# ============================================================
# COLOR ESTIMATION
# ============================================================

def estimate_color(
    frame,
    x1,
    y1,
    x2,
    y2
):

    try:

        x1 = int(max(0, x1))
        y1 = int(max(0, y1))
        x2 = int(min(frame.shape[1], x2))
        y2 = int(min(frame.shape[0], y2))

        crop = frame[
            y1:y2,
            x1:x2
        ]

        if crop.size == 0:
            return "unknown color"

        crop = cv2.resize(
            crop,
            (1, 1)
        )

        b, g, r = crop[0, 0]

        r = int(r)
        g = int(g)
        b = int(b)

        if (
            r > 180
            and g > 180
            and b > 180
        ):
            return "white/light"

        if (
            r < 60
            and g < 60
            and b < 60
        ):
            return "black/dark"

        if (
            r > g * 1.35
            and r > b * 1.35
        ):
            return "red"

        if (
            g > r * 1.25
            and g > b * 1.20
        ):
            return "green"

        if (
            b > r * 1.25
            and b > g * 1.15
        ):
            return "blue"

        if (
            r > 140
            and g > 90
            and b < 80
        ):
            return "yellow/orange"

        if (
            r > 100
            and b > 100
            and g < 100
        ):
            return "purple"

        if (
            abs(r - g) < 25
            and abs(g - b) < 25
        ):
            return "gray"

        return "mixed color"

    except Exception:

        return "unknown color"


# ============================================================
# SIZE
# ============================================================

def estimate_size(
    box_width,
    box_height,
    image_width,
    image_height
):

    denominator = (
        image_width *
        image_height
    )

    if denominator <= 0:
        return "unknown size"

    ratio = (
        box_width *
        box_height
    ) / denominator

    if ratio > 0.45:
        return "large"

    if ratio > 0.20:
        return "medium-large"

    if ratio > 0.08:
        return "medium"

    if ratio > 0.025:
        return "small"

    return "very small"


# ============================================================
# POSITION
# ============================================================

def determine_position(
    center_x,
    width
):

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


# ============================================================
# VERTICAL POSITION
# ============================================================

def determine_vertical_position(
    center_y,
    height
):

    if height <= 0:
        return "in the camera view"

    ratio = center_y / height

    if ratio < 0.33:
        return "upper part of the camera view"

    if ratio <= 0.66:
        return "middle of the camera view"

    return "lower part of the camera view"


# ============================================================
# DISTANCE
# ============================================================

def estimate_distance(
    box_height,
    image_height
):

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


# ============================================================
# MEMORY
# ============================================================

def learn_object(
    user_name,
    object_name,
    color,
    position,
    distance,
    size,
    description
):

    now = datetime.now().isoformat()

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id
        FROM memories
        WHERE user_name = ?
        AND object_name = ?
        AND position = ?
    """, (
        user_name,
        object_name,
        position
    ))

    existing = cursor.fetchone()

    if existing:

        cursor.execute("""
            UPDATE memories

            SET
                color = ?,
                distance = ?,
                size = ?,
                description = ?,
                last_seen = ?,
                observations =
                    observations + 1

            WHERE id = ?

        """, (
            color,
            distance,
            size,
            description,
            now,
            existing["id"]
        ))

        is_new = False

    else:

        cursor.execute("""
            INSERT INTO memories (

                user_name,
                object_name,
                color,
                position,
                distance,
                size,
                description,
                first_seen,
                last_seen

            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

        """, (
            user_name,
            object_name,
            color,
            position,
            distance,
            size,
            description,
            now,
            now
        ))

        is_new = True

    conn.commit()
    conn.close()

    return is_new


# ============================================================
# MEMORY COUNT
# ============================================================

def get_memory_count(user_name):

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT COUNT(*) AS count
        FROM memories
        WHERE user_name = ?
    """, (user_name,))

    result = cursor.fetchone()

    conn.close()

    return result["count"]


# ============================================================
# LEARNED LABEL COUNT
# ============================================================

def get_learned_label_count(user_name):

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT COUNT(*) AS count
        FROM learned_labels
        WHERE user_name = ?
    """, (user_name,))

    result = cursor.fetchone()

    conn.close()

    return result["count"]


# ============================================================
# TOTAL LEARNED
# ============================================================

def get_total_learned_count(user_name):

    return (
        get_memory_count(user_name)
        +
        get_learned_label_count(user_name)
    )


# ============================================================
# TRAINING EXAMPLE COUNT
# ============================================================

def get_training_example_count(user_name):

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT COUNT(*) AS count
        FROM training_examples
        WHERE user_name = ?
    """, (user_name,))

    result = cursor.fetchone()

    conn.close()

    return result["count"]


# ============================================================
# ENVIRONMENT
# ============================================================

def get_known_environment(user_name):

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            object_name,
            color,
            position,
            distance,
            size,
            description,
            observations

        FROM memories

        WHERE user_name = ?

        ORDER BY observations DESC

    """, (user_name,))

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# LEARNED LABELS
# ============================================================

def get_learned_labels(user_name):

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            original_class,
            learned_label,
            color,
            description,
            created_at,
            last_seen,
            observations

        FROM learned_labels

        WHERE user_name = ?

        ORDER BY last_seen DESC

    """, (user_name,))

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


def get_custom_label(
    user_name,
    original_class
):

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT learned_label
        FROM learned_labels

        WHERE user_name = ?
        AND original_class = ?

        ORDER BY observations DESC

        LIMIT 1

    """, (
        user_name,
        original_class
    ))

    result = cursor.fetchone()

    conn.close()

    if result:
        return result["learned_label"]

    return None


# ============================================================
# DETECTION LOG
# ============================================================

def save_detection_log(
    user_name,
    track_id,
    object_name,
    original_class,
    confidence,
    color,
    size,
    position,
    distance,
    description,
    event_type
):

    now = datetime.now().isoformat()

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO detection_logs (

            user_name,
            track_id,
            object_name,
            original_class,
            confidence,
            color,
            size,
            position,
            distance,
            description,
            event_type,
            created_at

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

    """, (
        user_name,
        track_id,
        object_name,
        original_class,
        confidence,
        color,
        size,
        position,
        distance,
        description,
        event_type,
        now
    ))

    conn.commit()
    conn.close()

    return now


# ============================================================
# GET LOGS
# ============================================================

def get_detection_logs(user_name):

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            track_id,
            object_name,
            original_class,
            confidence,
            color,
            size,
            position,
            distance,
            description,
            event_type,
            created_at

        FROM detection_logs

        WHERE user_name = ?

        ORDER BY id DESC

    """, (user_name,))

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# SAFE FILE NAME
# ============================================================

def safe_filename(value):

    value = str(value).strip()

    value = re.sub(
        r"[^a-zA-Z0-9_\- ]+",
        "",
        value
    )

    value = value.replace(
        " ",
        "_"
    )

    if not value:
        value = "unknown"

    return value[:80]


# ============================================================
# TRAINING CLASS MAP
# ============================================================

def load_training_classes():

    if not os.path.exists(
        TRAINING_CLASSES_FILE
    ):

        return {}

    try:

        with open(
            TRAINING_CLASSES_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except Exception:

        return {}


def save_training_classes(classes):

    with open(
        TRAINING_CLASSES_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            classes,
            file,
            indent=2
        )


def get_training_class_id(label):

    label = label.strip()

    classes = load_training_classes()

    if label in classes:
        return int(classes[label])

    used_ids = [
        int(value)
        for value in classes.values()
    ]

    next_id = (
        max(used_ids) + 1
        if used_ids
        else 0
    )

    classes[label] = next_id

    save_training_classes(
        classes
    )

    return next_id


# ============================================================
# SAVE TRAINING EXAMPLE
#
# Saves:
# 1. Full frame
# 2. Object crop
# 3. YOLO label for the crop
#
# The crop is intentionally used for the label because it
# contains only the object the user explicitly selected.
# ============================================================

def save_training_example(
    user_name,
    track_id,
    label,
    original_class,
    frame,
    box_pixels,
    confidence
):

    try:

        if frame is None:
            return {
                "success": False,
                "error": "No frame supplied."
            }

        x1, y1, x2, y2 = [
            int(round(value))
            for value in box_pixels
        ]

        height, width = frame.shape[:2]

        x1 = max(
            0,
            min(x1, width - 1)
        )

        y1 = max(
            0,
            min(y1, height - 1)
        )

        x2 = max(
            x1 + 1,
            min(x2, width)
        )

        y2 = max(
            y1 + 1,
            min(y2, height)
        )

        crop = frame[
            y1:y2,
            x1:x2
        ]

        if crop.size == 0:

            return {
                "success": False,
                "error": "Object crop is empty."
            }

        unique_id = uuid.uuid4().hex[:12]

        safe_label = safe_filename(
            label
        )

        # ----------------------------------------------------
        # Full frame
        # ----------------------------------------------------

        frame_filename = (
            f"{safe_label}_"
            f"{unique_id}.jpg"
        )

        frame_path = os.path.join(
            TRAINING_IMAGES_DIR,
            frame_filename
        )

        cv2.imwrite(
            frame_path,
            frame
        )

        # ----------------------------------------------------
        # Object crop
        # ----------------------------------------------------

        crop_filename = (
            f"{safe_label}_"
            f"{unique_id}_crop.jpg"
        )

        crop_path = os.path.join(
            TRAINING_CROPS_DIR,
            crop_filename
        )

        cv2.imwrite(
            crop_path,
            crop
        )

        # ----------------------------------------------------
        # YOLO label
        #
        # Because the crop contains the selected object,
        # the object's bounding box is the full crop.
        # ----------------------------------------------------

        class_id = get_training_class_id(
            label
        )

        label_filename = (
            f"{safe_label}_"
            f"{unique_id}.txt"
        )

        label_path = os.path.join(
            TRAINING_LABELS_DIR,
            label_filename
        )

        with open(
            label_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                f"{class_id} "
                f"0.5 0.5 1.0 1.0\n"
            )

        # ----------------------------------------------------
        # Database
        # ----------------------------------------------------

        conn = get_db()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO training_examples (

                user_name,
                track_id,
                original_class,
                learned_label,
                image_path,
                crop_path,
                label_path,
                confidence,
                created_at

            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

        """, (
            user_name,
            track_id,
            original_class,
            label,
            frame_path,
            crop_path,
            label_path,
            float(confidence),
            datetime.now().isoformat()
        ))

        conn.commit()
        conn.close()

        return {

            "success": True,

            "image_path":
                frame_path,

            "crop_path":
                crop_path,

            "label_path":
                label_path,

            "class_id":
                class_id

        }

    except Exception as exc:

        print(
            "Training example error:",
            exc
        )

        return {

            "success": False,

            "error":
                str(exc)

        }


# ============================================================
# TRAINING EXAMPLES
# ============================================================

def get_training_examples(user_name):

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            track_id,
            original_class,
            learned_label,
            image_path,
            crop_path,
            label_path,
            confidence,
            created_at

        FROM training_examples

        WHERE user_name = ?

        ORDER BY id DESC

    """, (user_name,))

    rows = cursor.fetchall()

    conn.close()

    return [
        dict(row)
        for row in rows
    ]


# ============================================================
# DESCRIBE DETECTIONS
# ============================================================

def build_detection_description(
    detections
):

    if not detections:

        return (
            "I do not currently see "
            "any detected objects."
        )

    descriptions = []

    for detection in detections:

        name = detection.get(
            "class",
            "unknown object"
        )

        position = detection.get(
            "position",
            "in the camera view"
        )

        distance = detection.get(
            "distance",
            "unknown distance"
        )

        color = detection.get(
            "color",
            "unknown color"
        )

        size = detection.get(
            "size",
            "unknown size"
        )

        confidence = detection.get(
            "confidence_percent",
            0
        )

        descriptions.append(
            (
                f"{name}, {color}, "
                f"{size}, {position}, "
                f"{distance}, "
                f"{confidence:.0f}% confidence"
            )
        )

    if len(descriptions) == 1:

        return (
            "I currently see "
            + descriptions[0]
            + "."
        )

    return (
        "I currently see "
        + str(len(descriptions))
        + " objects. "
        + ". ".join(
            descriptions
        )
        + "."
    )


# ============================================================
# SESSION
# ============================================================

@app.post("/session")
def create_session():

    data = request.get_json() or {}

    user_name = (
        str(
            data.get("name")
            or "Guest"
        ).strip()
        or "Guest"
    )

    permanent = bool(
        data.get(
            "permanent",
            False
        )
    )

    now = datetime.now().isoformat()

    reset_runtime_session(
        user_name
    )

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO users (
            name,
            permanent,
            created_at,
            last_seen
        )

        VALUES (?, ?, ?, ?)

        ON CONFLICT(name)
        DO UPDATE SET
            permanent = excluded.permanent,
            last_seen = excluded.last_seen

    """, (
        user_name,
        int(permanent),
        now,
        now
    ))

    cursor.execute("""
        INSERT INTO sessions (
            user_name,
            started_at
        )

        VALUES (?, ?)

    """, (
        user_name,
        now
    ))

    conn.commit()
    conn.close()

    return jsonify({

        "success":
            True,

        "user":
            user_name,

        "permanent":
            permanent,

        "known_objects":
            get_memory_count(
                user_name
            ),

        "learned_labels":
            get_learned_label_count(
                user_name
            ),

        "total_learned":
            get_total_learned_count(
                user_name
            ),

        "training_examples":
            get_training_example_count(
                user_name
            ),

        "message":
            "New vision session started."

    })


# ============================================================
# RESET SESSION
# ============================================================

@app.post("/reset-session")
def reset_session():

    data = request.get_json() or {}

    user_name = (
        str(
            data.get("user")
            or "Guest"
        ).strip()
        or "Guest"
    )

    reset_runtime_session(
        user_name
    )

    return jsonify({

        "success":
            True,

        "message":
            (
                "Current detection session reset. "
                "Previously learned objects remain saved."
            ),

        "new_detections":
            0,

        "learned_this_session":
            0

    })


# ============================================================
# ENVIRONMENT
# ============================================================

@app.get("/environment")
def environment():

    user_name = request.args.get(
        "user",
        "Guest"
    )

    return jsonify({

        "success":
            True,

        "user":
            user_name,

        "known_objects":
            get_known_environment(
                user_name
            ),

        "learned_labels":
            get_learned_labels(
                user_name
            ),

        "memory_count":
            get_memory_count(
                user_name
            ),

        "learned_count":
            get_total_learned_count(
                user_name
            ),

        "training_examples":
            get_training_example_count(
                user_name
            )

    })


# ============================================================
# LOGS
# ============================================================

@app.get("/logs")
def logs():

    user_name = request.args.get(
        "user",
        "Guest"
    )

    return jsonify({

        "success":
            True,

        "user":
            user_name,

        "logs":
            get_detection_logs(
                user_name
            )

    })


# ============================================================
# TRAINING EXAMPLES API
# ============================================================

@app.get("/training-examples")
def training_examples():

    user_name = request.args.get(
        "user",
        "Guest"
    )

    examples = get_training_examples(
        user_name
    )

    return jsonify({

        "success":
            True,

        "user":
            user_name,

        "count":
            len(examples),

        "examples":
            examples

    })


# ============================================================
# HOME
# ============================================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )


# ============================================================
# DETECTION
# ============================================================

@app.post("/detect")
def detect():

    if "frame" not in request.files:

        return jsonify({

            "success":
                False,

            "error":
                "No frame supplied"

        }), 400

    user_name = (
        str(
            request.form.get(
                "user",
                "Guest"
            )
        ).strip()
        or "Guest"
    )

    try:

        data = request.files[
            "frame"
        ].read()

        frame = cv2.imdecode(
            np.frombuffer(
                data,
                np.uint8
            ),
            cv2.IMREAD_COLOR
        )

        if frame is None:

            return jsonify({

                "success":
                    False,

                "error":
                    "Invalid image"

            }), 400

        height, width = (
            frame.shape[:2]
        )

        if width <= 0 or height <= 0:

            return jsonify({

                "success":
                    False,

                "error":
                    "Invalid frame dimensions"

            }), 400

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
            time.perf_counter()
            - start_time
        ) * 1000

        session = get_runtime_session(
            user_name
        )

        detections = []

        newly_announced = []

        needs_label = []

        now_timestamp = time.time()

        # ----------------------------------------------------
        # PROCESS DETECTIONS
        # ----------------------------------------------------

        for result in results:

            if result.boxes is None:
                continue

            names = result.names

            for box in result.boxes:

                confidence = float(
                    box.conf[0]
                )

                class_id = int(
                    box.cls[0]
                )

                original_class = str(
                    names[class_id]
                )

                x1, y1, x2, y2 = (
                    box.xyxy[0].tolist()
                )

                x1 = max(
                    0,
                    min(x1, width)
                )

                y1 = max(
                    0,
                    min(y1, height)
                )

                x2 = max(
                    0,
                    min(x2, width)
                )

                y2 = max(
                    0,
                    min(y2, height)
                )

                if x2 <= x1 or y2 <= y1:
                    continue

                box_pixels = [
                    x1,
                    y1,
                    x2,
                    y2
                ]

                box_width = (
                    x2 - x1
                )

                box_height = (
                    y2 - y1
                )

                center_x = (
                    x1 + x2
                ) / 2

                center_y = (
                    y1 + y2
                ) / 2

                position = determine_position(
                    center_x,
                    width
                )

                vertical_position = (
                    determine_vertical_position(
                        center_y,
                        height
                    )
                )

                distance = estimate_distance(
                    box_height,
                    height
                )

                size = estimate_size(
                    box_width,
                    box_height,
                    width,
                    height
                )

                color = estimate_color(
                    frame,
                    x1,
                    y1,
                    x2,
                    y2
                )

                # ------------------------------------------------
                # CUSTOM LABEL
                # ------------------------------------------------

                custom_label = get_custom_label(
                    user_name,
                    original_class
                )

                object_name = (
                    custom_label
                    if custom_label
                    else original_class
                )

                # ------------------------------------------------
                # TRACK
                # ------------------------------------------------

                track_id = find_matching_track(
                    session,
                    box_pixels,
                    original_class
                )

                if track_id is None:

                    track_id = (
                        f"{safe_filename(user_name)}_"
                        f"{uuid.uuid4().hex[:8]}"
                    )

                    session["tracks"][
                        track_id
                    ] = {

                        "track_id":
                            track_id,

                        "original_class":
                            original_class,

                        "object_name":
                            object_name,

                        "box_pixels":
                            box_pixels,

                        "first_seen_timestamp":
                            now_timestamp,

                        "last_seen_timestamp":
                            now_timestamp,

                        "stable_frames":
                            1,

                        "announced":
                            False,

                        "needs_label":
                            confidence <
                            ANNOUNCE_CONFIDENCE,

                        "manual_label":
                            custom_label,

                        "color":
                            color,

                        "position":
                            position,

                        "vertical_position":
                            vertical_position,

                        "distance":
                            distance,

                        "size":
                            size,

                        "last_confidence":
                            confidence

                    }

                else:

                    track = session["tracks"][
                        track_id
                    ]

                    track["box_pixels"] = (
                        box_pixels
                    )

                    track[
                        "last_seen_timestamp"
                    ] = now_timestamp

                    track[
                        "stable_frames"
                    ] += 1

                    track["color"] = color

                    track["position"] = position

                    track[
                        "vertical_position"
                    ] = vertical_position

                    track["distance"] = distance

                    track["size"] = size

                    track[
                        "last_confidence"
                    ] = confidence

                    if custom_label:

                        track[
                            "object_name"
                        ] = custom_label

                        track[
                            "manual_label"
                        ] = custom_label

                track = session["tracks"][
                    track_id
                ]

                # ------------------------------------------------
                # DETECTION STATE
                # ------------------------------------------------

                if track["announced"]:

                    detection_state = (
                        "already_detected"
                    )

                    box_state = "detected"

                elif confidence < ANNOUNCE_CONFIDENCE:

                    detection_state = (
                        "needs_label"
                    )

                    box_state = "unknown"

                    track[
                        "needs_label"
                    ] = True

                elif (
                    track["stable_frames"]
                    >= STABLE_FRAMES_REQUIRED
                ):

                    detection_state = "new"

                    box_state = "new"

                    # --------------------------------------------
                    # ANNOUNCE ONCE
                    # --------------------------------------------

                    if not track["announced"]:

                        description = (
                            f"{color} "
                            f"{object_name}, "
                            f"{size}, "
                            f"{position}, "
                            f"{distance}"
                        )

                        is_new_memory = learn_object(

                            user_name,

                            object_name,

                            color,

                            position,

                            distance,

                            size,

                            description

                        )

                        timestamp = save_detection_log(

                            user_name,

                            track_id,

                            object_name,

                            original_class,

                            confidence,

                            color,

                            size,

                            position,

                            distance,

                            description,

                            "NEW_DETECTION"

                        )

                        track[
                            "announced"
                        ] = True

                        track[
                            "needs_label"
                        ] = False

                        session[
                            "new_detections_count"
                        ] += 1

                        session[
                            "announced_classes"
                        ].add(
                            object_name
                        )

                        newly_announced.append({

                            "track_id":
                                track_id,

                            "name":
                                object_name,

                            "original_class":
                                original_class,

                            "confidence":
                                round(
                                    confidence,
                                    3
                                ),

                            "confidence_percent":
                                round(
                                    confidence * 100,
                                    1
                                ),

                            "color":
                                color,

                            "size":
                                size,

                            "position":
                                position,

                            "vertical_position":
                                vertical_position,

                            "distance":
                                distance,

                            "message":
                                (
                                    f"I detected "
                                    f"{object_name}. "
                                    f"It is "
                                    f"{position}, "
                                    f"{distance}."
                                ),

                            "timestamp":
                                timestamp,

                            "is_new_memory":
                                is_new_memory

                        })

                else:

                    detection_state = (
                        "stabilizing"
                    )

                    box_state = "new"

                # ------------------------------------------------
                # LABEL QUEUE
                # ------------------------------------------------

                if (
                    detection_state ==
                    "needs_label"
                ):

                    needs_label.append({

                        "track_id":
                            track_id,

                        "suggested_label":
                            original_class,

                        "confidence":
                            round(
                                confidence * 100,
                                1
                            ),

                        "color":
                            color,

                        "position":
                            position,

                        "distance":
                            distance,

                        "box": [

                            round(
                                x1 / width,
                                5
                            ),

                            round(
                                y1 / height,
                                5
                            ),

                            round(
                                x2 / width,
                                5
                            ),

                            round(
                                y2 / height,
                                5
                            )

                        ],

                        "message":
                            (
                                "I need a name "
                                "for this object."
                            )

                    })

                # ------------------------------------------------
                # DESCRIPTION
                # ------------------------------------------------

                description = (
                    f"{color} "
                    f"{object_name}, "
                    f"{size}, "
                    f"{position}, "
                    f"{vertical_position}, "
                    f"{distance}"
                )

                # ------------------------------------------------
                # FRONTEND DETECTION
                # ------------------------------------------------

                detections.append({

                    "track_id":
                        track_id,

                    "class":
                        object_name,

                    "original_class":
                        original_class,

                    "confidence":
                        round(
                            confidence,
                            3
                        ),

                    "confidence_percent":
                        round(
                            confidence * 100,
                            1
                        ),

                    "color":
                        color,

                    "size":
                        size,

                    "position":
                        position,

                    "vertical_position":
                        vertical_position,

                    "distance":
                        distance,

                    "description":
                        description,

                    "state":
                        detection_state,

                    "box_state":
                        box_state,

                    "announced":
                        track["announced"],

                    "needs_label":
                        track["needs_label"],

                    "box": [

                        round(
                            x1 / width,
                            5
                        ),

                        round(
                            y1 / height,
                            5
                        ),

                        round(
                            x2 / width,
                            5
                        ),

                        round(
                            y2 / height,
                            5
                        )

                    ],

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

        # --------------------------------------------------------
        # REMOVE OLD TRACKS
        # --------------------------------------------------------

        old_tracks = []

        for track_id, track in session[
            "tracks"
        ].items():

            if (
                now_timestamp -
                track["last_seen_timestamp"]
                > TRACK_TIMEOUT_SECONDS
            ):

                old_tracks.append(
                    track_id
                )

        for track_id in old_tracks:

            del session[
                "tracks"
            ][track_id]

        # --------------------------------------------------------
        # SORT
        # --------------------------------------------------------

        detections.sort(
            key=lambda d:
                d["confidence"],
            reverse=True
        )

        # --------------------------------------------------------
        # NAVIGATION
        # --------------------------------------------------------

        if newly_announced:

            if len(newly_announced) == 1:

                primary = newly_announced[0]

                navigation_message = (
                    f"{primary['message']} "
                    "Detection logged. "
                    "Moving to the next object."
                )

            else:

                names = ", ".join(
                    item["name"]
                    for item in newly_announced
                )

                navigation_message = (
                    f"I found {len(newly_announced)} "
                    f"new objects: {names}. "
                    "They have been logged. "
                    "Moving to the next object."
                )

        elif needs_label:

            navigation_message = (
                "I found an object that needs "
                "your label. Click its bounding box "
                "to teach me its name."
            )

        elif detections:

            navigation_message = (
                "Known objects remain visible. "
                "I will not repeat them. "
                "Looking for the next new object."
            )

        else:

            navigation_message = (
                "No new objects detected. "
                "Scanning the camera view."
            )

        # --------------------------------------------------------
        # RESPONSE
        # --------------------------------------------------------

        return jsonify({

            "success":
                True,

            "user":
                user_name,

            "detections":
                detections,

            "new_detections":
                newly_announced,

            "needs_label":
                needs_label,

            "new_detections_count":
                session[
                    "new_detections_count"
                ],

            "learned_this_session":
                session[
                    "learned_this_session"
                ],

            "inference_ms":
                round(
                    inference_ms,
                    1
                ),

            "memory_count":
                get_memory_count(
                    user_name
                ),

            "learned_labels":
                get_learned_label_count(
                    user_name
                ),

            "total_learned":
                get_total_learned_count(
                    user_name
                ),

            "training_examples":
                get_training_example_count(
                    user_name
                ),

            "active_tracks":
                len(
                    session["tracks"]
                ),

            "navigation":
                navigation_message,

            "voice":
                (
                    " ".join(
                        item["message"]
                        for item in newly_announced
                    )
                    if newly_announced
                    else navigation_message
                ),

            "model":
                MODEL_NAME,

            "timestamp":
                datetime.now().isoformat()

        })

    except Exception as exc:

        print(
            "VAISHU detection error:",
            exc
        )

        return jsonify({

            "success":
                False,

            "error":
                str(exc)

        }), 500


# ============================================================
# DESCRIBE CURRENT DETECTIONS
#
# Frontend can send the detections it currently has.
# ============================================================

@app.post("/describe")
def describe():

    data = request.get_json() or {}

    detections = data.get(
        "detections",
        []
    )

    description = build_detection_description(
        detections
    )

    return jsonify({

        "success":
            True,

        "description":
            description,

        "count":
            len(detections)

    })


# ============================================================
# MANUAL LABEL / LEARNING
#
# Supports JSON OR multipart/form-data.
#
# Multipart allows the browser to send the current camera
# frame so we can save a training example.
# ============================================================

@app.post("/learn-label")
def learn_label():

    user_name = "Guest"
    track_id = None
    label = ""
    frame = None

    # --------------------------------------------------------
    # JSON request
    # --------------------------------------------------------

    if request.is_json:

        data = request.get_json() or {}

        user_name = (
            str(
                data.get("user")
                or "Guest"
            ).strip()
            or "Guest"
        )

        track_id = data.get(
            "track_id"
        )

        label = (
            data.get("label")
            or ""
        ).strip()

    # --------------------------------------------------------
    # Multipart request
    # --------------------------------------------------------

    else:

        user_name = (
            str(
                request.form.get(
                    "user",
                    "Guest"
                )
            ).strip()
            or "Guest"
        )

        track_id = request.form.get(
            "track_id"
        )

        label = (
            request.form.get(
                "label",
                ""
            )
            .strip()
        )

        if "frame" in request.files:

            try:

                frame_data = request.files[
                    "frame"
                ].read()

                frame = cv2.imdecode(
                    np.frombuffer(
                        frame_data,
                        np.uint8
                    ),
                    cv2.IMREAD_COLOR
                )

            except Exception as exc:

                print(
                    "Could not decode learning frame:",
                    exc
                )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if not label:

        return jsonify({

            "success":
                False,

            "error":
                "Please provide a label."

        }), 400

    if len(label) > 100:

        return jsonify({

            "success":
                False,

            "error":
                "Label is too long."

        }), 400

    session = get_runtime_session(
        user_name
    )

    track = session[
        "tracks"
    ].get(track_id)

    if not track:

        return jsonify({

            "success":
                False,

            "error":
                "Detection is no longer active."

        }), 404

    original_class = track[
        "original_class"
    ]

    now = datetime.now().isoformat()

    # --------------------------------------------------------
    # SAVE LEARNED LABEL
    # --------------------------------------------------------

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id
        FROM learned_labels

        WHERE user_name = ?
        AND original_class = ?
        AND learned_label = ?

    """, (
        user_name,
        original_class,
        label
    ))

    existing = cursor.fetchone()

    description = (
        f"{track['color']} "
        f"{label}, "
        f"{track['size']}, "
        f"{track['position']}, "
        f"{track['distance']}"
    )

    if existing:

        cursor.execute("""
            UPDATE learned_labels

            SET
                color = ?,
                description = ?,
                last_seen = ?,
                observations =
                    observations + 1

            WHERE id = ?

        """, (
            track["color"],
            description,
            now,
            existing["id"]
        ))

    else:

        cursor.execute("""
            INSERT INTO learned_labels (

                user_name,
                original_class,
                learned_label,
                color,
                description,
                created_at,
                last_seen

            )

            VALUES (?, ?, ?, ?, ?, ?, ?)

        """, (
            user_name,
            original_class,
            label,
            track["color"],
            description,
            now,
            now
        ))

    conn.commit()
    conn.close()

    # --------------------------------------------------------
    # UPDATE CURRENT TRACK
    # --------------------------------------------------------

    track[
        "object_name"
    ] = label

    track[
        "manual_label"
    ] = label

    track[
        "needs_label"
    ] = False

    track[
        "announced"
    ] = True

    # --------------------------------------------------------
    # REGULAR MEMORY
    # --------------------------------------------------------

    learn_object(

        user_name,

        label,

        track["color"],

        track["position"],

        track["distance"],

        track["size"],

        description

    )

    # --------------------------------------------------------
    # LOG MANUAL LEARNING
    # --------------------------------------------------------

    save_detection_log(

        user_name,

        track_id,

        label,

        original_class,

        1.0,

        track["color"],

        track["size"],

        track["position"],

        track["distance"],

        description,

        "MANUAL_LABEL"

    )

    # --------------------------------------------------------
    # SAVE TRAINING EXAMPLE
    # --------------------------------------------------------

    training_result = {

        "success":
            False,

        "error":
            "No camera frame supplied."

    }

    if frame is not None:

        training_result = save_training_example(

            user_name,

            track_id,

            label,

            original_class,

            frame,

            track["box_pixels"],

            track.get(
                "last_confidence",
                1.0
            )

        )

    # --------------------------------------------------------
    # SESSION COUNTER
    # --------------------------------------------------------

    session[
        "learned_this_session"
    ] += 1

    return jsonify({

        "success":
            True,

        "track_id":
            track_id,

        "label":
            label,

        "original_class":
            original_class,

        "message":
            f"Learned this object as {label}.",

        "memory_count":
            get_memory_count(
                user_name
            ),

        "learned_labels":
            get_learned_label_count(
                user_name
            ),

        "total_learned":
            get_total_learned_count(
                user_name
            ),

        "learned_this_session":
            session[
                "learned_this_session"
            ],

        "training_examples":
            get_training_example_count(
                user_name
            ),

        "training_saved":
            training_result.get(
                "success",
                False
            ),

        "training":
            training_result

    })


# ============================================================
# DELETE LEARNED LABEL
# ============================================================

@app.post("/delete-learned-label")
def delete_learned_label():

    data = request.get_json() or {}

    user_name = (
        str(
            data.get("user")
            or "Guest"
        ).strip()
        or "Guest"
    )

    label_id = data.get(
        "id"
    )

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM learned_labels

        WHERE id = ?
        AND user_name = ?

    """, (
        label_id,
        user_name
    ))

    deleted = cursor.rowcount

    conn.commit()
    conn.close()

    return jsonify({

        "success":
            deleted > 0,

        "message":
            (
                "Learned label deleted."
                if deleted
                else
                "Learned label not found."
            ),

        "total_learned":
            get_total_learned_count(
                user_name
            )

    })


# ============================================================
# TRAINING STATUS
# ============================================================

@app.get("/training-status")
def get_training_status():

    return jsonify({

        "success":
            True,

        **training_status

    })


# ============================================================
# TRAIN MODEL
#
# This is intentionally separate from "learning".
#
# Learning = storing the label/example.
#
# Training = actually fine-tuning a YOLO model.
#
# Because YOLO custom training requires a properly constructed
# dataset, this endpoint checks the available examples first.
# ============================================================

@app.post("/train")
def train_model():

    global training_status

    if training_status["running"]:

        return jsonify({

            "success":
                False,

            "error":
                "Training is already running."

        }), 409

    data = request.get_json() or {}

    user_name = (
        str(
            data.get("user")
            or "Guest"
        ).strip()
        or "Guest"
    )

    epochs = data.get(
        "epochs",
        20
    )

    try:

        epochs = int(epochs)

    except Exception:

        epochs = 20

    epochs = max(
        1,
        min(
            epochs,
            100
        )
    )

    examples = get_training_examples(
        user_name
    )

    if not examples:

        return jsonify({

            "success":
                False,

            "error":
                (
                    "There are no training examples yet. "
                    "Click an object, choose Learn, and "
                    "provide a label first."
                ),

            "training_examples":
                0

        }), 400

    # --------------------------------------------------------
    # Start background training.
    # --------------------------------------------------------

    training_status = {

        "running":
            True,

        "message":
            (
                f"Training started using "
                f"{len(examples)} examples."
            ),

        "started_at":
            datetime.now().isoformat(),

        "finished_at":
            None,

        "error":
            None

    }

    thread = threading.Thread(
        target=run_training,
        args=(
            user_name,
            epochs
        ),
        daemon=True
    )

    thread.start()

    return jsonify({

        "success":
            True,

        "message":
            (
                "Training started in the background."
            ),

        "training_examples":
            len(examples),

        "epochs":
            epochs

    })


# ============================================================
# BACKGROUND TRAINING
#
# NOTE:
# The saved crop examples are intended as a starting dataset.
# For production-quality custom detection, collect many varied
# examples under different lighting, positions, distances and
# backgrounds.
# ============================================================

def run_training(
    user_name,
    epochs
):

    global model
    global training_status

    with training_lock:

        try:

            examples = get_training_examples(
                user_name
            )

            if not examples:

                raise RuntimeError(
                    "No training examples found."
                )

            classes = load_training_classes()

            if not classes:

                raise RuntimeError(
                    "No training classes found."
                )

            # ------------------------------------------------
            # Create training dataset structure.
            # ------------------------------------------------

            dataset_root = os.path.join(
                TRAINING_DIR,
                "dataset"
            )

            train_images = os.path.join(
                dataset_root,
                "images",
                "train"
            )

            train_labels = os.path.join(
                dataset_root,
                "labels",
                "train"
            )

            os.makedirs(
                train_images,
                exist_ok=True
            )

            os.makedirs(
                train_labels,
                exist_ok=True
            )

            # ------------------------------------------------
            # Copy crop examples into dataset.
            # ------------------------------------------------

            import shutil

            valid_examples = 0

            for example in examples:

                crop_path = example[
                    "crop_path"
                ]

                if not os.path.exists(
                    crop_path
                ):
                    continue

                image_name = os.path.basename(
                    crop_path
                )

                destination_image = os.path.join(
                    train_images,
                    image_name
                )

                shutil.copy2(
                    crop_path,
                    destination_image
                )

                label_name = (
                    os.path.splitext(
                        image_name
                    )[0]
                    + ".txt"
                )

                class_id = int(
                    classes[
                        example[
                            "learned_label"
                        ]
                    ]
                )

                destination_label = os.path.join(
                    train_labels,
                    label_name
                )

                with open(
                    destination_label,
                    "w",
                    encoding="utf-8"
                ) as file:

                    file.write(
                        f"{class_id} "
                        f"0.5 0.5 1.0 1.0\n"
                    )

                valid_examples += 1

            if valid_examples == 0:

                raise RuntimeError(
                    "No valid training images found."
                )

            # ------------------------------------------------
            # Create dataset YAML.
            # ------------------------------------------------

            names = [
                None
            ] * len(classes)

            for name, class_id in classes.items():

                class_id = int(class_id)

                while len(names) <= class_id:
                    names.append(None)

                names[class_id] = name

            names = [
                name
                if name
                else f"class_{index}"
                for index, name
                in enumerate(names)
            ]

            yaml_path = os.path.join(
                dataset_root,
                "data.yaml"
            )

            yaml_lines = [

                f"path: {os.path.abspath(dataset_root)}",

                "train: images/train",

                "val: images/train",

                f"nc: {len(names)}",

                "names:"

            ]

            for index, name in enumerate(names):

                escaped_name = str(
                    name
                ).replace(
                    "'",
                    "''"
                )

                yaml_lines.append(
                    f"  {index}: '{escaped_name}'"
                )

            with open(
                yaml_path,
                "w",
                encoding="utf-8"
            ) as file:

                file.write(
                    "\n".join(
                        yaml_lines
                    )
                )

            training_status[
                "message"
            ] = (
                f"Training YOLO model with "
                f"{valid_examples} examples."
            )

            # ------------------------------------------------
            # Train
            # ------------------------------------------------

            training_model = YOLO(
                MODEL_NAME
            )

            training_model.train(

                data=yaml_path,

                epochs=epochs,

                imgsz=IMAGE_SIZE,

                project=TRAINING_DIR,

                name="vaishu_custom_model",

                exist_ok=True,

                verbose=True

            )

            # ------------------------------------------------
            # Find resulting model.
            # ------------------------------------------------

            best_model = os.path.join(

                TRAINING_DIR,

                "vaishu_custom_model",

                "weights",

                "best.pt"

            )

            if os.path.exists(
                best_model
            ):

                # Do not automatically replace the running
                # model. Save it separately and report it.

                training_status[
                    "message"
                ] = (
                    "Training completed. "
                    f"Model saved at {best_model}"
                )

            else:

                training_status[
                    "message"
                ] = (
                    "Training completed, but "
                    "best.pt was not found."
                )

            training_status[
                "running"
            ] = False

            training_status[
                "finished_at"
            ] = datetime.now().isoformat()

        except Exception as exc:

            print(
                "VAISHU training error:",
                exc
            )

            training_status[
                "running"
            ] = False

            training_status[
                "error"
            ] = str(exc)

            training_status[
                "message"
            ] = "Training failed."

            training_status[
                "finished_at"
            ] = datetime.now().isoformat()


# ============================================================
# DOWNLOAD LOGS - CSV
# ============================================================

@app.get("/download-logs/csv")
def download_csv():

    user_name = request.args.get(
        "user",
        "Guest"
    )

    logs = get_detection_logs(
        user_name
    )

    output = io.StringIO()

    if logs:

        fieldnames = list(
            logs[0].keys()
        )

    else:

        fieldnames = [
            "id",
            "track_id",
            "object_name",
            "original_class",
            "confidence",
            "color",
            "size",
            "position",
            "distance",
            "description",
            "event_type",
            "created_at"
        ]

    writer = csv.DictWriter(
        output,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(logs)

    response = make_response(
        output.getvalue()
    )

    response.headers[
        "Content-Type"
    ] = "text/csv"

    response.headers[
        "Content-Disposition"
    ] = (
        "attachment; "
        "filename=vaishu_detection_logs.csv"
    )

    return response


# ============================================================
# DOWNLOAD LOGS - JSON
# ============================================================

@app.get("/download-logs/json")
def download_json():

    user_name = request.args.get(
        "user",
        "Guest"
    )

    logs = get_detection_logs(
        user_name
    )

    response = make_response(
        json.dumps(
            logs,
            indent=2
        )
    )

    response.headers[
        "Content-Type"
    ] = "application/json"

    response.headers[
        "Content-Disposition"
    ] = (
        "attachment; "
        "filename=vaishu_detection_logs.json"
    )

    return response


# ============================================================
# DOWNLOAD LOGS - TXT
# ============================================================

@app.get("/download-logs/txt")
def download_txt():

    user_name = request.args.get(
        "user",
        "Guest"
    )

    logs = get_detection_logs(
        user_name
    )

    lines = []

    lines.append(
        "VAISHU AI VISION ASSISTANT"
    )

    lines.append(
        f"User: {user_name}"
    )

    lines.append(
        "=" * 70
    )

    for entry in logs:

        lines.append(
            f"[{entry['created_at']}] "
            f"{entry['object_name']} | "
            f"{entry['description']} | "
            f"{entry['event_type']}"
        )

    response = make_response(
        "\n".join(lines)
    )

    response.headers[
        "Content-Type"
    ] = "text/plain"

    response.headers[
        "Content-Disposition"
    ] = (
        "attachment; "
        "filename=vaishu_detection_logs.txt"
    )

    return response


# ============================================================
# PDF
# ============================================================

@app.post("/download-pdf")
def download_pdf():

    try:

        from reportlab.lib.pagesizes import letter

        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle
        )

        from reportlab.lib import colors

        from reportlab.lib.styles import (
            getSampleStyleSheet
        )

        from reportlab.lib.enums import (
            TA_CENTER
        )

        from io import BytesIO

        data = request.get_json() or {}

        user_name = data.get(
            "user",
            "Guest"
        )

        logs = data.get(
            "logs"
        )

        if not logs:

            logs = get_detection_logs(
                user_name
            )

        buffer = BytesIO()

        document = SimpleDocTemplate(

            buffer,

            pagesize=letter,

            rightMargin=35,

            leftMargin=35,

            topMargin=35,

            bottomMargin=35

        )

        styles = (
            getSampleStyleSheet()
        )

        title_style = (
            styles["Title"]
        )

        title_style.alignment = (
            TA_CENTER
        )

        story = []

        story.append(
            Paragraph(
                "Vaishu AI Vision Assistant",
                title_style
            )
        )

        story.append(
            Spacer(1, 10)
        )

        story.append(
            Paragraph(
                f"User: {user_name}",
                styles["Heading2"]
            )
        )

        story.append(
            Paragraph(
                "Detection and Learning Report",
                styles["Heading2"]
            )
        )

        story.append(
            Spacer(1, 10)
        )

        table_data = [[
            "Time",
            "Object",
            "Confidence",
            "Position",
            "Distance",
            "Event"
        ]]

        for entry in logs:

            try:

                confidence_value = float(
                    entry.get(
                        "confidence",
                        0
                    )
                )

            except Exception:

                confidence_value = 0

            table_data.append([

                str(
                    entry.get(
                        "created_at",
                        ""
                    )
                )[:19],

                str(
                    entry.get(
                        "object_name",
                        ""
                    )
                ),

                (
                    f"{confidence_value * 100:.1f}%"
                ),

                str(
                    entry.get(
                        "position",
                        ""
                    )
                ),

                str(
                    entry.get(
                        "distance",
                        ""
                    )
                ),

                str(
                    entry.get(
                        "event_type",
                        ""
                    )
                )

            ])

        table = Table(
            table_data,
            repeatRows=1
        )

        table.setStyle(
            TableStyle([

                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.lightgrey
                ),

                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey
                ),

                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP"
                ),

                (
                    "FONTSIZE",
                    (0, 0),
                    (-1, -1),
                    7
                )

            ])
        )

        story.append(table)

        document.build(
            story
        )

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

            "success":
                False,

            "error":
                str(exc)

        }), 500


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return jsonify({

        "status":
            "online",

        "assistant":
            "Vaishu",

        "model":
            MODEL_NAME,

        "memory_database":
            os.path.exists(
                DATABASE
            ),

        "training_directory":
            os.path.exists(
                TRAINING_DIR
            ),

        "training_running":
            training_status[
                "running"
            ]

    })


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print("                 VAISHU AI")
    print("              GOD'S EYE ASSISTANT")
    print("=" * 70)
    print()
    print("Vision model :", MODEL_NAME)
    print("Confidence   :", CONFIDENCE_THRESHOLD)
    print("Announce at  :", ANNOUNCE_CONFIDENCE)
    print("Image size   :", IMAGE_SIZE)
    print("Memory       :", DATABASE)
    print("Training     :", TRAINING_DIR)
    print()
    print("Open:")
    print("http://127.0.0.1:5000")
    print()
    print("=" * 70)

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False,

        threaded=True

    )
