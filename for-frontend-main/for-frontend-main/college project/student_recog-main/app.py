import base64
import json
import os
import sys
import time
import webbrowser
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from urllib import error, parse, request

import cv2
import numpy as np

try:
    from flask import Flask, jsonify, request as flask_request, send_from_directory
except ImportError:
    Flask = None
    jsonify = None
    flask_request = None
    send_from_directory = None


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "dataset"
MODEL_DIR = DATA_DIR / "model"
STUDENTS_FILE = DATA_DIR / "students.json"
TEACHERS_FILE = DATA_DIR / "teachers.json"
TRAINER_FILE = MODEL_DIR / "trainer.yml"
TIMETABLE_FILE = DATA_DIR / "timetable.json"
ALERTS_DIR = DATA_DIR / "alerts"
INDEX_FILE = BASE_DIR / "index.html"
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
FACE_IMAGE_SIZE = (100, 100)
DETECTION_RESIZE_SCALE = 0.6
CAPTURE_DETECTION_RESIZE_SCALE = 0.8
CAPTURE_DETECTION_MIN_NEIGHBORS = 5
CAPTURE_DETECTION_MIN_SIZE = (30, 30)
CAMERA_FRAME_WIDTH = 1280
CAMERA_FRAME_HEIGHT = 720
CAMERA_WARMUP_FRAMES = 5
CAPTURE_SAMPLE_INTERVAL_SECONDS = 0.18
CAPTURE_DUPLICATE_THRESHOLD = 10.0
RECOGNITION_FRAME_SKIP = 1
RECOGNITION_STABLE_FRAMES = 3
DEFAULT_CAPTURE_SAMPLES = 25
DEFAULT_CONFIDENCE_THRESHOLD = 95.0
MAX_MONITORED_FACES = 25
IGNORED_ACTIVITIES = {
    "break",
    "lunch",
    "sports",
    "sport",
    "yoga",
    "net lab",
    "library",
    "club activity",
}
ALERT_COOLDOWN_SECONDS = 600
JSON_CACHE = {}
LAST_ALERT_TIMES = {}
DEFAULT_PARENT_ALERT_NAME = "Parent/Guardian"
DEFAULT_PARENT_ALERT_PHONE = "9897057701"
DEFAULT_PROCTOR_ALERT_NAME = "Proctor"
DEFAULT_PROCTOR_ALERT_PHONE = "8791301224"


def load_dotenv_file(file_path: Path) -> None:
    if not file_path.exists():
        return

    for raw_line in file_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


load_dotenv_file(BASE_DIR / ".env")


def env_flag(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in {"0", "false", "no", "off"}


def allow_browser_fallback_after_cloud_failure() -> bool:
    return env_flag("WHATSAPP_BROWSER_FALLBACK_ON_CLOUD_FAILURE", "0")


def default_teachers() -> dict:
    return {
        "default_alert_teacher_ids": ["teacher_1", "teacher_2"],
        "teachers": {
            "teacher_1": {
                "name": "Teacher 1",
                "phone": "9897057701",
                "subject": "Math",
                "department": "Science",
            },
            "teacher_2": {
                "name": "Teacher 2",
                "phone": "8791301224",
                "subject": "English",
                "department": "Humanities",
            },
        },
    }


def default_timetable() -> dict:
    weekdays = (
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    )
    template = [
        {"start": "09:00", "end": "09:50", "activity": "Math"},
        {"start": "09:50", "end": "10:40", "activity": "Science"},
        {"start": "10:40", "end": "11:00", "activity": "Break"},
        {"start": "11:00", "end": "11:50", "activity": "English"},
        {"start": "11:50", "end": "12:40", "activity": "Social Studies"},
        {"start": "12:40", "end": "13:20", "activity": "Lunch"},
        {"start": "13:20", "end": "14:10", "activity": "Computer"},
        {"start": "14:10", "end": "15:00", "activity": "Library"},
    ]
    return {
        "default_section": "A",
        "timezone_note": "Times are interpreted using the computer's local clock.",
        "sections": {
            "A": {
                "teacher_ids": ["teacher_1", "teacher_2"],
                "days": {
                    weekday: ([*template] if weekday != "sunday" else [])
                    for weekday in weekdays
                }
            }
        },
    }


def read_json_file(file_path: Path, default):
    if not file_path.exists():
        return default

    cache_key = str(file_path)
    try:
        mtime_ns = file_path.stat().st_mtime_ns
    except OSError:
        return default

    cached_entry = JSON_CACHE.get(cache_key)
    if cached_entry and cached_entry["mtime_ns"] == mtime_ns:
        return cached_entry["data"]

    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
        JSON_CACHE[cache_key] = {"mtime_ns": mtime_ns, "data": data}
        return data
    except json.JSONDecodeError:
        return default


def write_json_file(file_path: Path, data: dict) -> None:
    file_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    JSON_CACHE[str(file_path)] = {
        "mtime_ns": file_path.stat().st_mtime_ns,
        "data": data,
    }


def ensure_directories() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    if not STUDENTS_FILE.exists():
        STUDENTS_FILE.write_text("{}", encoding="utf-8")
    if not TEACHERS_FILE.exists():
        write_json_file(TEACHERS_FILE, default_teachers())
    if not TIMETABLE_FILE.exists():
        write_json_file(TIMETABLE_FILE, default_timetable())

def require_lbph():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise RuntimeError(
            "LBPH recognizer is unavailable.\n"
            "Install it with: pip install opencv-contrib-python"
        )
    return cv2.face.LBPHFaceRecognizer_create()


def load_students() -> dict:
    ensure_directories()
    return read_json_file(STUDENTS_FILE, {})


def save_students(students: dict) -> None:
    write_json_file(STUDENTS_FILE, students)


def load_timetable() -> dict:
    ensure_directories()
    return read_json_file(TIMETABLE_FILE, default_timetable())


def load_teachers() -> dict:
    ensure_directories()
    return read_json_file(TEACHERS_FILE, default_teachers())


def clean_student_value(value) -> str:
    return str(value or "").strip()


def get_sections() -> dict:
    timetable = load_timetable()
    return timetable.get("sections", {})


def get_default_section() -> str:
    timetable = load_timetable()
    default_section = timetable.get("default_section", "").strip()
    sections = get_sections()
    if default_section and default_section in sections:
        return default_section
    if sections:
        return next(iter(sections))
    return ""


def resolve_section(section_name: str | None = None) -> str:
    sections = get_sections()
    if not sections:
        return ""

    if section_name:
        normalized = section_name.strip().upper()
        for existing in sections:
            if existing.upper() == normalized:
                return existing

    return get_default_section()


def match_section_name(section_name: str | None = None) -> str:
    sections = get_sections()
    if not sections or not section_name:
        return ""

    normalized = section_name.strip().upper()
    for existing in sections:
        if existing.upper() == normalized:
            return existing
    return ""


def build_timetable_candidates(student: dict) -> list[str]:
    candidates = []
    raw_values = [
        student.get("section"),
        student.get("class_name"),
    ]

    course = clean_student_value(student.get("course")).upper().replace(" ", "")
    year = clean_student_value(student.get("year")).upper().replace(" ", "")
    class_name = clean_student_value(student.get("class_name")).upper().replace(" ", "")

    if course and year:
        raw_values.extend(
            [
                f"{course}{year}",
                f"{course}-{year}",
                f"{course} {year}",
            ]
        )

    if class_name and course and year:
        raw_values.append(f"{course}{year}{class_name}")

    for value in raw_values:
        cleaned = clean_student_value(value)
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)

    return candidates


def resolve_student_section(student: dict) -> str:
    for candidate in build_timetable_candidates(student):
        resolved = match_section_name(candidate)
        if resolved:
            return resolved
    return ""


def get_face_detector():
    detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    if detector.empty():
        raise RuntimeError("Failed to load Haar cascade for face detection.")
    return detector


def prepare_face_image(face_region) -> np.ndarray:
    face_region = cv2.resize(face_region, FACE_IMAGE_SIZE)
    return cv2.equalizeHist(face_region)


def prepare_color_face_image(face_region) -> np.ndarray:
    return cv2.resize(face_region, FACE_IMAGE_SIZE)


def detect_faces(
    detector,
    gray_frame,
    resize_scale: float = DETECTION_RESIZE_SCALE,
    min_neighbors: int = 6,
    min_size: tuple[int, int] = (40, 40),
):
    small_frame = cv2.resize(
        gray_frame,
        None,
        fx=resize_scale,
        fy=resize_scale,
        interpolation=cv2.INTER_LINEAR,
    )
    small_frame = cv2.equalizeHist(small_frame)
    detected_faces = detector.detectMultiScale(
        small_frame,
        scaleFactor=1.1,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )

    scale_back = 1.0 / resize_scale
    faces = []
    for (x, y, w, h) in detected_faces:
        faces.append(
            (
                int(x * scale_back),
                int(y * scale_back),
                int(w * scale_back),
                int(h * scale_back),
            )
        )
    faces.sort(key=lambda face: face[2] * face[3], reverse=True)
    return faces[:MAX_MONITORED_FACES]


def decode_image_payload(image_payload: str) -> np.ndarray:
    if not image_payload:
        raise ValueError("Image payload is required.")

    _, _, encoded_image = image_payload.partition(",")
    encoded_image = encoded_image or image_payload

    try:
        image_bytes = base64.b64decode(encoded_image)
    except ValueError as exc:
        raise ValueError("Invalid image payload.") from exc

    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image payload.")
    return frame


def analyze_frame_for_browser(
    frame: np.ndarray,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict:
    detector = get_face_detector()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(detector, gray)
    students = load_students()
    label_map = load_label_map()
    recognizer = None
    model_ready = False

    if TRAINER_FILE.exists() and label_map:
        recognizer = require_lbph()
        recognizer.read(str(TRAINER_FILE))
        model_ready = True

    detections = []
    alert_count = 0
    recognized_count = 0

    for (x, y, w, h) in faces:
        detection = {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "label": "Face detected",
            "student_id": "",
            "confidence": None,
            "status": "detected",
            "detail": "Face found in camera frame.",
        }

        if recognizer is not None:
            face_region = gray[y : y + h, x : x + w]
            face_region = prepare_face_image(face_region)
            label, confidence = recognizer.predict(face_region)
            student_id = label_map.get(str(label)) or label_map.get(label)
            student = students.get(student_id, {})

            detection["confidence"] = round(float(confidence), 1)

            if confidence < confidence_threshold and student:
                recognized_count += 1
                student_name = student.get("name") or student_id
                student_section = resolve_student_section(student) or student.get("section", "")
                monitoring_enabled, monitoring_text, active_slot = get_monitoring_decision(
                    section_name=student_section
                )

                activity = ""
                if active_slot:
                    activity = active_slot.get("activity", "")

                alert_result = None
                if student_section and (not monitoring_enabled or active_slot):
                    alert_result = maybe_send_student_alert(
                        frame,
                        student_id,
                        student,
                        student_section,
                        active_slot,
                    )
                    if alert_result.get("sent"):
                        alert_count += 1

                detail = (
                    f"{student_section} | {activity}"
                    if student_section and activity
                    else monitoring_text
                )
                if alert_result:
                    if alert_result.get("sent"):
                        detail += (
                            f" | Parent alert {describe_alert_delivery(alert_result['delivery_status'])}"
                        )
                    elif alert_result.get("reason") == "cooldown_active":
                        detail += (
                            f" | Alert cooldown active ({alert_result['cooldown_remaining']}s left)"
                        )

                detection.update(
                    {
                        "label": student_name,
                        "student_id": student_id,
                        "status": "recognized",
                        "detail": detail,
                        "monitoring_enabled": monitoring_enabled,
                        "alert_sent": bool(alert_result and alert_result.get("sent")),
                        "alert_delivery_status": (
                            alert_result.get("delivery_status", "")
                            if alert_result
                            else ""
                        ),
                    }
                )
            else:
                detection.update(
                    {
                        "label": "Unknown",
                        "status": "unknown",
                        "detail": "Face detected but no trained student matched this frame.",
                    }
                )

        detections.append(detection)

    status_text = "No face detected."
    if detections and model_ready and recognized_count:
        status_text = f"{recognized_count} recognized face(s) in the frame."
        if alert_count:
            status_text += f" {alert_count} parent alert(s) triggered."
    elif detections and model_ready:
        status_text = f"{len(detections)} face(s) detected, but no confident student match."
    elif detections:
        status_text = f"{len(detections)} face(s) detected. Train the model for name recognition."

    return {
        "ok": True,
        "face_count": len(detections),
        "recognized_count": recognized_count,
        "alert_count": alert_count,
        "model_ready": model_ready,
        "status_text": status_text,
        "detections": detections,
    }


def make_face_tracking_key(student_id: str, confidence: float, box: tuple[int, int, int, int]) -> str:
    x, y, w, h = box
    grid_x = x // 50
    grid_y = y // 50
    if student_id and confidence >= 0:
        return f"student:{student_id}:{grid_x}:{grid_y}"
    return f"unknown:{grid_x}:{grid_y}:{w // 20}:{h // 20}"


def configure_camera(camera) -> None:
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def open_camera(index: int = 0):
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open webcam at camera index {index}.")

    configure_camera(camera)
    for _ in range(CAMERA_WARMUP_FRAMES):
        camera.read()
    return camera


def should_close_window(window_name: str) -> bool:
    try:
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            return True
    except cv2.error:
        return False

    key = cv2.waitKey(10) & 0xFF
    return key in (ord("q"), ord("Q"), 27)


def face_difference_score(first_face: np.ndarray | None, second_face: np.ndarray) -> float:
    if first_face is None:
        return float("inf")
    return float(np.mean(cv2.absdiff(first_face, second_face)))


def compute_training_signature(label_map: dict) -> str:
    hasher = sha256()

    for label, student_id in sorted(label_map.items()):
        hasher.update(f"{label}:{student_id}|".encode("utf-8"))
        student_dir = DATASET_DIR / student_id
        for image_path in sorted(student_dir.glob("*.jpg")):
            stat = image_path.stat()
            hasher.update(
                f"{image_path.name}:{stat.st_size}:{stat.st_mtime_ns}|".encode("utf-8")
            )

    return hasher.hexdigest()


def save_training_metadata(metadata: dict) -> None:
    write_json_file(MODEL_DIR / "training_meta.json", metadata)


def load_training_metadata() -> dict:
    return read_json_file(MODEL_DIR / "training_meta.json", {})


def should_skip_training(label_map: dict) -> bool:
    if not TRAINER_FILE.exists():
        return False

    metadata = load_training_metadata()
    current_signature = compute_training_signature(label_map)
    return metadata.get("signature") == current_signature


def capture_student_faces(
    student_id: str,
    name: str,
    guardian_phone: str,
    guardian_name: str = "",
    course: str = "",
    class_name: str = "",
    year: str = "",
    section: str = "",
    samples: int = DEFAULT_CAPTURE_SAMPLES,
    camera_index: int = 0,
) -> int:
    window_name = "Capture Student Faces"
    detector = get_face_detector()
    students = load_students()
    existing_student = students.get(student_id, {})
    updated_student = {
        "name": name,
        "guardian_phone": guardian_phone,
        "guardian_name": guardian_name or existing_student.get("guardian_name", ""),
        "course": course or existing_student.get("course", ""),
        "class_name": class_name or existing_student.get("class_name", ""),
        "year": year or existing_student.get("year", ""),
        "section": section or existing_student.get("section", ""),
    }

    student_dir = DATASET_DIR / student_id
    student_dir.mkdir(parents=True, exist_ok=True)

    camera = open_camera(camera_index)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print(f"\nCapturing face samples for {name} ({student_id})")
    print("Press 'q', 'Q', Esc, or close the window to stop early.\n")

    saved = 0
    last_saved_at = 0.0
    last_saved_face = None

    while saved < samples:
        success, frame = camera.read()
        if not success:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(
            detector,
            gray,
            resize_scale=CAPTURE_DETECTION_RESIZE_SCALE,
            min_neighbors=CAPTURE_DETECTION_MIN_NEIGHBORS,
            min_size=CAPTURE_DETECTION_MIN_SIZE,
        )

        guidance_text = "Look at the camera and move your head slightly between samples."
        guidance_color = (0, 220, 220)
        outline_color = (0, 165, 255)

        if faces:
            x, y, w, h = faces[0]
            color_face_region = frame[y : y + h, x : x + w]
            face_region = gray[y : y + h, x : x + w]
            face_region = prepare_face_image(face_region)
            now = time.time()
            difference_score = face_difference_score(last_saved_face, face_region)
            cv2.rectangle(frame, (x, y), (x + w, y + h), outline_color, 2)

            if now - last_saved_at < CAPTURE_SAMPLE_INTERVAL_SECONDS:
                guidance_text = "Hold steady for a moment while the next sample becomes available."
            elif difference_score < CAPTURE_DUPLICATE_THRESHOLD:
                guidance_text = "Move slightly or change expression so a new sample can be saved."
            else:
                file_path = student_dir / f"{saved + 1:03d}.jpg"
                cv2.imwrite(str(file_path), prepare_color_face_image(color_face_region))
                saved += 1
                last_saved_at = now
                last_saved_face = face_region
                guidance_text = f"Saved sample {saved}/{samples}."
                guidance_color = (50, 255, 50)
                outline_color = (0, 200, 0)
                cv2.rectangle(frame, (x, y), (x + w, y + h), outline_color, 2)
        else:
            guidance_text = "No face detected. Move closer, face the camera, and improve lighting."

        cv2.putText(
            frame,
            f"Samples: {saved}/{samples}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (50, 255, 50),
            2,
        )
        cv2.putText(
            frame,
            guidance_text,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            guidance_color,
            2,
        )

        cv2.imshow(window_name, frame)
        if should_close_window(window_name):
            break

    camera.release()
    cv2.destroyAllWindows()

    if saved == 0:
        try:
            student_dir.rmdir()
        except OSError:
            pass
        print("No face samples were captured, so this registration was not saved.")
        return 0

    students[student_id] = updated_student
    save_students(students)

    for image_path in student_dir.glob("*.jpg"):
        try:
            image_index = int(image_path.stem)
        except ValueError:
            continue
        if image_index > saved:
            try:
                image_path.unlink()
            except OSError:
                pass

    print(f"Saved {saved} face image(s) to {student_dir}")
    if saved < samples:
        print(
            f"Only {saved} of {samples} requested samples were captured. "
            "Recognition works best if you try again and collect more varied face angles."
        )
    return saved


def get_student_sample_count(student_id: str) -> int:
    student_dir = DATASET_DIR / student_id
    if not student_dir.exists():
        return 0
    return sum(1 for image_path in student_dir.glob("*.jpg") if image_path.is_file())


def load_last_saved_face(student_dir: Path) -> np.ndarray | None:
    image_paths = sorted(student_dir.glob("*.jpg"))
    if not image_paths:
        return None

    last_image = cv2.imread(str(image_paths[-1]), cv2.IMREAD_GRAYSCALE)
    if last_image is None:
        return None
    return prepare_face_image(last_image)


def save_browser_face_sample(student_id: str, frame: np.ndarray) -> dict:
    students = load_students()
    if student_id not in students:
        raise ValueError("Student not found.")

    student_dir = DATASET_DIR / student_id
    student_dir.mkdir(parents=True, exist_ok=True)

    detector = get_face_detector()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(
        detector,
        gray,
        resize_scale=CAPTURE_DETECTION_RESIZE_SCALE,
        min_neighbors=CAPTURE_DETECTION_MIN_NEIGHBORS,
        min_size=CAPTURE_DETECTION_MIN_SIZE,
    )

    if not faces:
        return {
            "saved": False,
            "reason": "No face detected. Face the camera and improve lighting.",
            "saved_count": get_student_sample_count(student_id),
        }

    x, y, w, h = faces[0]
    color_face_region = frame[y : y + h, x : x + w]
    face_region = gray[y : y + h, x : x + w]
    face_region = prepare_face_image(face_region)
    last_saved_face = load_last_saved_face(student_dir)
    difference_score = face_difference_score(last_saved_face, face_region)

    if difference_score < CAPTURE_DUPLICATE_THRESHOLD:
        return {
            "saved": False,
            "reason": "Move slightly or change expression before the next capture.",
            "saved_count": get_student_sample_count(student_id),
        }

    next_index = get_student_sample_count(student_id) + 1
    image_path = student_dir / f"{next_index:03d}.jpg"
    cv2.imwrite(str(image_path), prepare_color_face_image(color_face_region))

    return {
        "saved": True,
        "reason": f"Saved sample {next_index}.",
        "saved_count": next_index,
        "image_path": str(image_path),
    }


def load_training_data():
    students = load_students()
    faces = []
    labels = []
    label_map = {}
    next_label = 1

    for student_id in sorted(students.keys()):
        student_dir = DATASET_DIR / student_id
        if not student_dir.exists():
            continue

        image_paths = sorted(student_dir.glob("*.jpg"))
        if not image_paths:
            continue

        label_map[next_label] = student_id
        for image_path in image_paths:
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            faces.append(prepare_face_image(image))
            labels.append(next_label)

        next_label += 1

    return faces, labels, label_map


def save_label_map(label_map: dict) -> None:
    label_map_path = MODEL_DIR / "labels.json"
    label_map_path.write_text(json.dumps(label_map, indent=2), encoding="utf-8")


def load_label_map() -> dict:
    label_map_path = MODEL_DIR / "labels.json"
    if not label_map_path.exists():
        return {}
    return read_json_file(label_map_path, {})


def parse_minutes(value: str) -> int:
    hour_text, minute_text = value.split(":")
    return int(hour_text) * 60 + int(minute_text)


def get_day_slots(section_name: str | None = None, day_name: str | None = None) -> list:
    schedule = load_timetable()
    resolved_section = resolve_section(section_name)
    day_name = day_name or datetime.now().strftime("%A").lower()

    if resolved_section:
        section_days = schedule.get("sections", {}).get(resolved_section, {}).get("days", {})
        if day_name in section_days:
            return section_days.get(day_name, [])

    return schedule.get("days", {}).get(day_name, schedule.get(day_name, []))


def get_current_schedule_slot(
    now: datetime | None = None, section_name: str | None = None
) -> dict | None:
    now = now or datetime.now()
    day_name = now.strftime("%A").lower()
    day_slots = get_day_slots(section_name, day_name)
    current_minutes = now.hour * 60 + now.minute

    for slot in day_slots:
        try:
            start = parse_minutes(slot["start"])
            end = parse_minutes(slot["end"])
        except (KeyError, ValueError):
            continue
        if start <= current_minutes < end:
            return slot
    return None


def is_ignored_activity(activity: str) -> bool:
    normalized = activity.strip().lower()
    return any(ignored in normalized for ignored in IGNORED_ACTIVITIES)


def get_monitoring_decision(
    now: datetime | None = None, section_name: str | None = None
) -> tuple[bool, str, dict | None]:
    resolved_section = resolve_section(section_name)
    slot = get_current_schedule_slot(now, resolved_section)
    if not slot:
        if resolved_section:
            return (
                False,
                f"No active timetable slot right now for section {resolved_section}.",
                None,
            )
        return False, "No timetable slot is active right now.", None

    activity = slot.get("activity", "Unknown")
    if is_ignored_activity(activity):
        if resolved_section:
            return False, f"{resolved_section}: monitoring paused for {activity}.", slot
        return False, f"Monitoring paused for {activity}.", slot

    if resolved_section:
        return True, f"{resolved_section}: monitoring during {activity}.", slot
    return True, f"Monitoring during {activity}.", slot


def normalize_activity_name(activity: str) -> str:
    return activity.strip().lower()


def split_phone_numbers(value) -> list[str]:
    if isinstance(value, list):
        parts = value
    else:
        parts = str(value or "").split(",")
    numbers = []
    for part in parts:
        phone = str(part).strip()
        if phone:
            numbers.append(phone)
    return numbers


def make_contact(name: str, phone: str, role: str) -> dict | None:
    cleaned_name = str(name or "").strip()
    cleaned_phone = str(phone or "").strip()
    if not cleaned_phone:
        return None
    return {
        "name": cleaned_name or role.title(),
        "phone": cleaned_phone,
        "role": role,
    }


def dedupe_contacts(contacts: list[dict]) -> list[dict]:
    unique_contacts = []
    seen = set()
    for contact in contacts:
        phone = str(contact.get("phone", "")).strip()
        if not phone or phone in seen:
            continue
        seen.add(phone)
        unique_contacts.append(contact)
    return unique_contacts


def normalize_phone_number(phone: str) -> str:
    raw_phone = str(phone or "").strip()
    digits = "".join(character for character in raw_phone if character.isdigit())
    if not digits:
        return ""

    if raw_phone.startswith("+"):
        return digits

    default_country_code = "".join(
        character
        for character in os.getenv("WHATSAPP_DEFAULT_COUNTRY_CODE", "91")
        if character.isdigit()
    )
    if len(digits) == 10 and default_country_code:
        return f"{default_country_code}{digits}"
    return digits


def get_whatsapp_cloud_api_version() -> str:
    version = os.getenv("WHATSAPP_CLOUD_API_VERSION", "v23.0").strip()
    if not version:
        return "v23.0"
    if version.lower().startswith("v"):
        return version
    return f"v{version}"


def is_whatsapp_cloud_api_configured() -> bool:
    return bool(
        os.getenv("WHATSAPP_CLOUD_ACCESS_TOKEN", "").strip()
        and os.getenv("WHATSAPP_CLOUD_PHONE_NUMBER_ID", "").strip()
    )


def get_whatsapp_cloud_api_endpoint() -> str:
    phone_number_id = os.getenv("WHATSAPP_CLOUD_PHONE_NUMBER_ID", "").strip()
    if not phone_number_id:
        return ""
    return (
        f"https://graph.facebook.com/"
        f"{get_whatsapp_cloud_api_version()}/{phone_number_id}/messages"
    )


def build_whatsapp_url(phone: str, message: str) -> str:
    normalized_phone = normalize_phone_number(phone)
    if not normalized_phone:
        return ""
    return f"https://wa.me/{normalized_phone}?text={parse.quote(str(message or ''))}"


def append_image_url(message: str, payload: dict) -> str:
    image_url = str(payload.get("image_url", "")).strip()
    if image_url:
        return f"{message} Image: {image_url}"
    return message


def get_whatsapp_alert_targets(payload: dict) -> list[dict]:
    targets = []

    if env_flag("SEND_PARENT_ALERTS", "1"):
        parent_message = append_image_url(
            payload.get("parent_message") or payload.get("message") or "Student alert",
            payload,
        )
        for contact in payload.get("parent_contacts", []):
            if not isinstance(contact, dict):
                continue
            normalized_phone = normalize_phone_number(contact.get("phone", ""))
            url = build_whatsapp_url(normalized_phone, parent_message)
            if not url:
                continue
            targets.append(
                {
                    "name": contact.get("name", "Parent/Guardian"),
                    "phone": normalized_phone,
                    "role": "parent",
                    "message": parent_message,
                    "url": url,
                }
            )

    if env_flag("SEND_TEACHER_ALERTS", "1"):
        teacher_message = append_image_url(
            payload.get("teacher_message") or payload.get("message") or "Student alert",
            payload,
        )
        for contact in payload.get("teacher_contacts", []):
            if not isinstance(contact, dict):
                continue
            normalized_phone = normalize_phone_number(contact.get("phone", ""))
            url = build_whatsapp_url(normalized_phone, teacher_message)
            if not url:
                continue
            targets.append(
                {
                    "name": contact.get("name", "Teacher"),
                    "phone": normalized_phone,
                    "role": "teacher",
                    "message": teacher_message,
                    "url": url,
                }
            )

    unique_targets = []
    targets_by_phone = {}
    combined_message = append_image_url(
        payload.get("message") or "Student alert",
        payload,
    )
    for target in targets:
        phone = target.get("phone", "")
        if not phone:
            continue
        existing_target = targets_by_phone.get(phone)
        if not existing_target:
            targets_by_phone[phone] = target
            unique_targets.append(target)
            continue

        if target.get("message", "") != existing_target.get("message", ""):
            existing_target["message"] = combined_message
            existing_target["role"] = "mixed"
            existing_target["url"] = build_whatsapp_url(phone, combined_message)

    return unique_targets


def open_whatsapp_browser_targets(targets: list[dict]) -> bool:
    try:
        open_delay = max(
            0.0,
            float(os.getenv("WHATSAPP_BROWSER_OPEN_DELAY_SECONDS", "1.0")),
        )
    except ValueError:
        open_delay = 1.0

    opened_any = False
    for index, target in enumerate(targets):
        try:
            opened_any = webbrowser.open(target["url"], new=2) or opened_any
        except webbrowser.Error:
            continue

        if index < len(targets) - 1 and open_delay > 0:
            time.sleep(open_delay)

    return opened_any


def open_whatsapp_browser_alerts(payload: dict) -> bool:
    return open_whatsapp_browser_targets(get_whatsapp_alert_targets(payload))


def get_parent_recipients(student: dict) -> list[dict]:
    default_parent_contact = make_contact(
        DEFAULT_PARENT_ALERT_NAME,
        DEFAULT_PARENT_ALERT_PHONE,
        "parent",
    )
    # Route all parent alerts to the fixed control-room parent contact only.
    return [default_parent_contact] if default_parent_contact else []


def get_alert_delivery_status() -> str:
    if is_whatsapp_cloud_api_configured():
        status = (
            "Alert delivery mode: WhatsApp Cloud API. Alerts are sent directly "
            "through Meta using your configured business phone number."
        )
        if env_flag("WHATSAPP_BROWSER_ALERTS", "1") and allow_browser_fallback_after_cloud_failure():
            status += " Browser fallback is enabled if a Cloud API delivery fails."
        else:
            status += " Browser fallback is disabled, so no manual WhatsApp Web click flow is used."
        return status
    webhook_url = os.getenv("ALERT_WEBHOOK_URL", "").strip()
    if webhook_url:
        return f"Alert delivery mode: webhook POST to {webhook_url}."
    if env_flag("WHATSAPP_BROWSER_ALERTS", "1"):
        return (
            "Alert delivery mode: browser-based WhatsApp. The app will open "
            "prefilled WhatsApp chats in your default browser, and you will press send manually."
        )
    return "Alert delivery mode: local-only. Alerts will be saved locally without opening WhatsApp."


def teacher_contacts_from_ids(teacher_ids: list[str], teachers_data: dict) -> list[dict]:
    contacts = []
    teachers = teachers_data.get("teachers", {})
    for teacher_id in teacher_ids:
        teacher = teachers.get(teacher_id, {})
        contact = make_contact(teacher.get("name", teacher_id), teacher.get("phone", ""), "teacher")
        if contact:
            contact["teacher_id"] = teacher_id
            contacts.append(contact)
    return contacts


def get_teacher_recipients(section_name: str, slot: dict | None) -> list[dict]:
    proctor_contact = make_contact(
        DEFAULT_PROCTOR_ALERT_NAME,
        DEFAULT_PROCTOR_ALERT_PHONE,
        "teacher",
    )
    return [proctor_contact] if proctor_contact else []


def get_student_display_group(student: dict, resolved_section: str = "") -> str:
    return (
        resolved_section
        or clean_student_value(student.get("section"))
        or "Unassigned"
    )


def format_alert_timestamp(now: datetime | None = None) -> str:
    now = now or datetime.now()
    hour = now.strftime("%I").lstrip("0") or "0"
    return f"{now.strftime('%d %b %Y')}, {hour}:{now.strftime('%M %p')}"


def build_activity_alert_message(
    student_id: str,
    student: dict,
    timestamp: str,
) -> str:
    return (
        "🚨 ALERT: Student Activity Detected\n\n"
        f"Name: {student.get('name', 'Unknown Student')}\n"
        f"ID: {student_id}\n"
        "Status: Outside classroom during lecture\n\n"
        f"Time: {timestamp}\n\n"
        "Please take necessary action."
    )


def build_teacher_alert_message(
    student_id: str,
    student: dict,
    student_group: str,
    activity: str,
    timestamp: str,
) -> str:
    class_name = student.get("class_name") or student_group or "this class"
    return (
        f"Student of {class_name} is not present.\n"
        f"Student: {student.get('name', 'Unknown Student')} ({student_id})\n"
        f"Scheduled lecture: {activity}\n"
        f"Time: {timestamp}"
    )


def build_parent_alert_message(
    student_id: str,
    student: dict,
    student_group: str,
    activity: str,
    timestamp: str,
) -> str:
    return (
        "Your ward is not attending the class.\n"
        f"Student: {student.get('name', 'Unknown Student')} ({student_id})\n"
        f"Scheduled lecture: {activity}\n"
        f"Time: {timestamp}"
    )


def build_alert_payload(
    student_id: str,
    student: dict,
    section_name: str,
    slot: dict | None,
    image_path: Path,
) -> dict:
    activity = (
        slot.get("activity", "scheduled class")
        if slot
        else "outside scheduled timetable slot"
    )
    timestamp = format_alert_timestamp()
    student_group = get_student_display_group(student, section_name)
    parent_contacts = get_parent_recipients(student)
    teacher_contacts = get_teacher_recipients(section_name, slot)
    recipients = dedupe_contacts(parent_contacts + teacher_contacts)

    teacher_message = build_teacher_alert_message(
        student_id,
        student,
        student_group,
        activity,
        timestamp,
    )
    parent_message = build_parent_alert_message(
        student_id,
        student,
        student_group,
        activity,
        timestamp,
    )
    message = teacher_message

    payload = {
        "student_id": student_id,
        "student_name": student.get("name", ""),
        "section": student_group,
        "class_name": student.get("class_name", ""),
        "course": student.get("course", ""),
        "year": student.get("year", ""),
        "guardian_phone": student.get("guardian_phone", ""),
        "parent_contacts": parent_contacts,
        "parent_recipients": parent_contacts,
        "activity": activity,
        "timestamp": timestamp,
        "message": message,
        "teacher_message": teacher_message,
        "parent_message": parent_message,
        "image_path": str(image_path),
        "image_url": "",
        "teacher_contacts": teacher_contacts,
        "teacher_recipients": teacher_contacts,
        "recipients": recipients,
        "alert_type": "bunk_detection",
    }

    image_base_url = os.getenv("ALERT_IMAGE_BASE_URL", "").rstrip("/")
    if image_base_url:
        payload["image_url"] = f"{image_base_url}/{image_path.name}"

    return payload


def save_alert_snapshot(frame, student_id: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    alert_path = ALERTS_DIR / f"{student_id}_{timestamp}.jpg"
    cv2.imwrite(str(alert_path), frame)
    return alert_path


def maybe_send_student_alert(
    frame,
    student_id: str,
    student: dict,
    student_section: str,
    active_slot: dict | None,
) -> dict:
    current_time = datetime.now().timestamp()
    last_alert_time = LAST_ALERT_TIMES.get(student_id, 0.0)
    if current_time - last_alert_time < ALERT_COOLDOWN_SECONDS:
        return {
            "sent": False,
            "reason": "cooldown_active",
            "cooldown_remaining": max(
                0,
                int(ALERT_COOLDOWN_SECONDS - (current_time - last_alert_time)),
            ),
        }

    image_path = save_alert_snapshot(frame, student_id)
    alert_payload = build_alert_payload(
        student_id,
        student,
        student_section,
        active_slot,
        image_path,
    )
    delivery_status = send_alert(alert_payload)
    LAST_ALERT_TIMES[student_id] = current_time

    return {
        "sent": True,
        "delivery_status": delivery_status,
        "image_path": str(image_path),
        "recipient_summary": ", ".join(
            f"{contact['name']} ({contact['phone']})"
            for contact in alert_payload.get("recipients", [])
        ) or "no configured recipients",
    }


def parse_whatsapp_cloud_api_error(response_text: str) -> str:
    if not response_text:
        return "Empty error response from WhatsApp Cloud API."

    try:
        response_data = json.loads(response_text)
    except json.JSONDecodeError:
        return response_text.strip()

    error_data = response_data.get("error", {})
    parts = []
    message = str(error_data.get("message", "")).strip()
    if message:
        parts.append(message)
    if error_data.get("code") is not None:
        parts.append(f"code {error_data['code']}")
    if error_data.get("error_subcode") is not None:
        parts.append(f"subcode {error_data['error_subcode']}")
    return " | ".join(parts) or "Unknown WhatsApp Cloud API error."


def send_whatsapp_cloud_message(phone: str, message: str) -> tuple[bool, str]:
    endpoint = get_whatsapp_cloud_api_endpoint()
    access_token = os.getenv("WHATSAPP_CLOUD_ACCESS_TOKEN", "").strip()
    normalized_phone = normalize_phone_number(phone)

    if not endpoint or not access_token:
        return False, "WhatsApp Cloud API credentials are not configured."
    if not normalized_phone:
        return False, "Recipient phone number is invalid."

    request_body = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": normalized_phone,
        "type": "text",
        "text": {
            "preview_url": env_flag("WHATSAPP_CLOUD_PREVIEW_URL", "0"),
            "body": str(message or "").strip(),
        },
    }
    req = request.Request(
        endpoint,
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=15) as response:
            response_text = response.read().decode("utf-8", errors="replace")
            try:
                response_data = json.loads(response_text) if response_text else {}
            except json.JSONDecodeError:
                response_data = {}
            message_id = ""
            messages = response_data.get("messages", [])
            if isinstance(messages, list) and messages:
                message_id = str(messages[0].get("id", "")).strip()
            return True, message_id or "sent"
    except error.HTTPError as exc:
        response_text = exc.read().decode("utf-8", errors="replace")
        return False, parse_whatsapp_cloud_api_error(response_text)
    except error.URLError as exc:
        return False, str(exc.reason or exc)


def send_whatsapp_cloud_alerts(payload: dict) -> tuple[int, list[dict]]:
    targets = get_whatsapp_alert_targets(payload)
    if not targets or not is_whatsapp_cloud_api_configured():
        return 0, targets

    sent_count = 0
    failed_targets = []

    for target in targets:
        success, result = send_whatsapp_cloud_message(
            target.get("phone", ""),
            target.get("message", ""),
        )
        if success:
            sent_count += 1
            continue

        failed_targets.append({**target, "error": result})
        print(
            f"WhatsApp Cloud API failed for {target.get('name', 'Recipient')} "
            f"({target.get('phone', '')}): {result}"
        )

    return sent_count, failed_targets


def send_alert(payload: dict) -> str:
    if is_whatsapp_cloud_api_configured():
        sent_count, failed_targets = send_whatsapp_cloud_alerts(payload)
        if sent_count and not failed_targets:
            return "whatsapp_cloud_sent"
        if sent_count:
            if (
                allow_browser_fallback_after_cloud_failure()
                and env_flag("WHATSAPP_BROWSER_ALERTS", "1")
                and open_whatsapp_browser_targets(
                failed_targets
                )
            ):
                return "whatsapp_cloud_partial_browser_opened"
            return "whatsapp_cloud_partial"
        if failed_targets:
            if (
                allow_browser_fallback_after_cloud_failure()
                and env_flag("WHATSAPP_BROWSER_ALERTS", "1")
                and open_whatsapp_browser_targets(
                    failed_targets
                )
            ):
                return "whatsapp_cloud_failed_browser_opened"
            return "whatsapp_cloud_failed"

    webhook_url = os.getenv("ALERT_WEBHOOK_URL", "").strip()
    if webhook_url:
        req = request.Request(
            webhook_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        token = os.getenv("ALERT_WEBHOOK_TOKEN", "").strip()
        if token:
            req.add_header("Authorization", f"Bearer {token}")

        try:
            with request.urlopen(req, timeout=10) as response:
                if 200 <= response.status < 300:
                    return "webhook_sent"
        except (error.URLError, error.HTTPError):
            pass

    if env_flag("WHATSAPP_BROWSER_ALERTS", "1") and open_whatsapp_browser_alerts(payload):
        return "whatsapp_browser_opened"

    return "saved_locally"


def describe_alert_delivery(delivery_status: str) -> str:
    labels = {
        "whatsapp_cloud_sent": "sent by WhatsApp Cloud API",
        "whatsapp_cloud_partial": "partially sent by WhatsApp Cloud API",
        "whatsapp_cloud_failed": "failed on WhatsApp Cloud API",
        "whatsapp_cloud_partial_browser_opened": (
            "partially sent by WhatsApp Cloud API, with failed recipients opened in browser"
        ),
        "whatsapp_cloud_failed_browser_opened": (
            "failed on WhatsApp Cloud API, and recipients were opened in browser fallback"
        ),
        "webhook_sent": "sent by webhook",
        "whatsapp_browser_opened": "opened in WhatsApp browser tabs",
        "saved_locally": "saved locally",
    }
    return labels.get(delivery_status, delivery_status.replace("_", " "))


def send_test_whatsapp_message() -> None:
    if not is_whatsapp_cloud_api_configured():
        raise RuntimeError(
            "Set WHATSAPP_CLOUD_ACCESS_TOKEN and WHATSAPP_CLOUD_PHONE_NUMBER_ID "
            "in .env before sending a test message."
        )

    phone = input(
        "Enter recipient phone number (include country code or a local 10-digit number): "
    ).strip()
    if not phone:
        raise ValueError("Recipient phone number is required.")

    default_message = (
        "Test alert from Student Recognition System at "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    message = input(f"Enter test message [{default_message}]: ").strip() or default_message

    success, result = send_whatsapp_cloud_message(phone, message)
    normalized_phone = normalize_phone_number(phone) or phone
    if not success:
        raise RuntimeError(
            f"WhatsApp Cloud API test failed for {normalized_phone}: {result}"
        )

    print(
        f"WhatsApp Cloud API test message sent to {normalized_phone}. "
        f"Message ID: {result}"
    )


def train_model() -> None:
    recognizer = require_lbph()
    faces, labels, label_map = load_training_data()

    if not faces:
        raise RuntimeError(
            "No training data found. Register a student and capture face samples first."
        )

    if should_skip_training(label_map):
        print("Training skipped because the dataset has not changed.")
        print(f"Existing trained model is already up to date at {TRAINER_FILE}")
        return

    recognizer.train(faces, np.array(labels))
    recognizer.save(str(TRAINER_FILE))
    save_label_map(label_map)
    save_training_metadata(
        {
            "signature": compute_training_signature(label_map),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "image_count": len(faces),
            "student_count": len(label_map),
        }
    )

    print(f"Model trained successfully with {len(faces)} images.")
    print(f"Saved trained model to {TRAINER_FILE}")


def recognize_faces(
    section_name: str,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> None:
    if not TRAINER_FILE.exists():
        raise RuntimeError("Trained model not found. Please train the model first.")
    if not get_sections():
        raise RuntimeError("No timetable sections found. Please check timetable.json.")

    recognizer = require_lbph()
    recognizer.read(str(TRAINER_FILE))
    label_map = load_label_map()
    students = load_students()
    detector = get_face_detector()

    camera = open_camera()
    window_name = "Student Face Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("\nRunning live recognition for all registered students.")
    print("Press 'q', 'Q', Esc, or close the window to quit.\n")
    print(
        f"Loaded {len(label_map)} trained student(s). "
        f"Recognition threshold: {confidence_threshold:.1f}"
    )

    frame_index = 0
    recognized_faces = []
    recognition_history = {}

    while True:
        success, frame = camera.read()
        if not success:
            continue

        frame_index += 1
        cv2.putText(
            frame,
            "Scanning students and checking their own timetable...",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        if frame_index % (RECOGNITION_FRAME_SKIP + 1) == 1 or not recognized_faces:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(detector, gray)
            new_recognized_faces = []
            next_recognition_history = {}

            cv2.putText(
                frame,
                f"Faces in frame: {len(faces)} / {MAX_MONITORED_FACES}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 220, 0),
                2,
            )

            for (x, y, w, h) in faces:
                face_region = gray[y : y + h, x : x + w]
                face_region = prepare_face_image(face_region)
                label, confidence = recognizer.predict(face_region)

                student_id = label_map.get(str(label)) or label_map.get(label)
                student = students.get(student_id, {})
                student_section = resolve_student_section(student)

                tracked_student_id = student_id if confidence < confidence_threshold and student else ""
                identity_key = make_face_tracking_key(
                    tracked_student_id,
                    confidence,
                    (x, y, w, h),
                )
                history_count = recognition_history.get(identity_key, 0) + 1
                next_recognition_history[identity_key] = history_count
                is_stable = history_count >= RECOGNITION_STABLE_FRAMES

                if confidence < confidence_threshold and student and is_stable:
                    if not student_section:
                        text = (
                            f"{student['name']} | ID: {student_id} | "
                            "No matching timetable section"
                        )
                        color = (0, 165, 255)
                    else:
                        monitoring_enabled, _, active_slot = get_monitoring_decision(
                            section_name=student_section
                        )
                        current_activity = (
                            active_slot.get("activity", "No active class")
                            if active_slot
                            else "No active class"
                        )
                        text = (
                            f"{student['name']} | ID: {student_id} | "
                            f"Section: {student_section} | {current_activity}"
                        )
                        color = (50, 220, 50)
                    if student_section and (not monitoring_enabled or active_slot):
                        alert_result = maybe_send_student_alert(
                            frame,
                            student_id,
                            student,
                            student_section,
                            active_slot,
                        )
                        if alert_result.get("sent"):
                            print(
                                f"Alert {describe_alert_delivery(alert_result['delivery_status'])} for "
                                f"{student['name']} ({student_id}) at {alert_result['image_path']}. "
                                f"Recipients: {alert_result['recipient_summary']}"
                            )
                else:
                    if is_stable:
                        text = f"Low match / Unknown | Confidence: {confidence:.1f}"
                    else:
                        text = "Scanning..."
                    color = (0, 215, 255) if not is_stable else (20, 20, 255)

                new_recognized_faces.append(
                    {
                        "box": (x, y, w, h),
                        "text": text,
                        "color": color,
                        "confidence": confidence,
                    }
                )

            recognized_faces = new_recognized_faces
            recognition_history = next_recognition_history

        cv2.putText(
            frame,
            f"Tracking up to {MAX_MONITORED_FACES} faces",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 220, 0),
            2,
        )

        for recognized_face in recognized_faces:
            x, y, w, h = recognized_face["box"]
            color = recognized_face["color"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                recognized_face["text"],
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
            cv2.putText(
                frame,
                f"Confidence: {recognized_face['confidence']:.1f}",
                (x, y + h + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        cv2.imshow(window_name, frame)
        if should_close_window(window_name):
            break

    camera.release()
    cv2.destroyAllWindows()


def prompt_student_details():
    student_id = input("Enter student ID: ").strip()
    name = input("Enter student name: ").strip()
    guardian_name = input("Enter parent/guardian name: ").strip()
    guardian_phone = input(
        "Enter parent/guardian phone number(s) (comma-separated if more than one): "
    ).strip()
    course = input("Enter student course/branch (example: CS, IT, AIML): ").strip()
    year = input("Enter student year (example: 1, 2, 3, 4): ").strip()
    class_name = input(
        "Enter student class/group/section label (example: CS2 or A): "
    ).strip()
    available_sections = ", ".join(get_sections().keys())

    if not student_id or not name:
        raise ValueError("Student ID and student name are required.")
    if not course:
        raise ValueError("Student course/branch is required.")
    if not year:
        raise ValueError("Student year is required.")

    candidate_section = class_name or f"{course}{year}"
    resolved_section = match_section_name(candidate_section)
    if get_sections() and not resolved_section:
        raise ValueError(
            f"No timetable section matched '{candidate_section}'. "
            f"Available sections: {available_sections}"
        )

    return (
        student_id,
        name,
        guardian_name,
        guardian_phone,
        course.upper(),
        class_name.upper(),
        year,
        resolved_section,
    )


def normalize_student_input_payload(payload: dict) -> tuple[dict, str]:
    student_id = str(payload.get("student_id", "")).strip()
    name = str(payload.get("name", "")).strip()
    guardian_name = str(payload.get("guardian_name", "")).strip()
    guardian_phone = str(payload.get("guardian_phone", "")).strip()
    course = str(payload.get("course", "")).strip().upper()
    year = str(payload.get("year", "")).strip()
    class_name = str(payload.get("class_name", "")).strip().upper()

    if not student_id or not name:
        raise ValueError("Student ID and student name are required.")
    if not course:
        raise ValueError("Student course/branch is required.")
    if not year:
        raise ValueError("Student year is required.")

    candidate_section = class_name or f"{course}{year}"
    resolved_section = match_section_name(candidate_section)
    if get_sections() and not resolved_section:
        available_sections = ", ".join(get_sections().keys())
        raise ValueError(
            f"No timetable section matched '{candidate_section}'. "
            f"Available sections: {available_sections}"
        )

    normalized_student = {
        "name": name,
        "guardian_name": guardian_name,
        "guardian_phone": guardian_phone,
        "course": course,
        "class_name": class_name,
        "year": year,
        "section": resolved_section,
    }
    return normalized_student, student_id


def parse_student_registration_options(payload: dict) -> tuple[bool, int, int]:
    capture_faces = str(payload.get("capture_faces", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    raw_camera_index = str(payload.get("camera_index", "0")).strip() or "0"
    raw_sample_count = str(payload.get("sample_count", str(DEFAULT_CAPTURE_SAMPLES))).strip()
    raw_sample_count = raw_sample_count or str(DEFAULT_CAPTURE_SAMPLES)

    try:
        camera_index = int(raw_camera_index)
    except ValueError as exc:
        raise ValueError("Camera index must be a valid integer.") from exc

    try:
        sample_count = int(raw_sample_count)
    except ValueError as exc:
        raise ValueError("Sample count must be a valid integer.") from exc

    if sample_count <= 0:
        raise ValueError("Sample count must be greater than zero.")

    return capture_faces, camera_index, sample_count


def normalize_faculty_input_payload(payload: dict) -> tuple[dict, str, bool]:
    teacher_id = str(payload.get("teacher_id", "")).strip()
    name = str(payload.get("name", "")).strip()
    phone = str(payload.get("phone", "")).strip()
    subject = str(payload.get("subject", "")).strip()
    department = str(payload.get("department", "")).strip()
    make_default = bool(payload.get("default_alert", False))

    if not teacher_id:
        raise ValueError("Faculty ID is required.")
    if not name:
        raise ValueError("Faculty name is required.")
    if not phone:
        raise ValueError("Faculty phone is required.")

    faculty = {
        "name": name,
        "phone": phone,
        "subject": subject,
        "department": department,
    }
    return faculty, teacher_id, make_default


def validate_timetable_payload(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Timetable payload must be a JSON object.")

    sections = payload.get("sections")
    if not isinstance(sections, dict) or not sections:
        raise ValueError("Timetable must contain at least one section.")

    default_section = str(payload.get("default_section", "")).strip()
    if default_section and default_section not in sections:
        raise ValueError("Default section must exist in timetable sections.")

    return payload


def prompt_monitor_section() -> str:
    sections = get_sections()
    if not sections:
        return ""

    default_section = get_default_section()
    options = ", ".join(sections.keys())
    value = input(
        f"Enter section to monitor [{default_section}] ({options}): "
    ).strip()
    resolved = resolve_section(value or default_section)
    if not resolved:
        raise ValueError("Invalid section selected.")
    return resolved


def print_menu() -> None:
    print("\nStudent Recognition System")
    print("1. Register student and capture face samples")
    print("2. Train recognition model")
    print("3. Start timetable-aware live monitoring for all students")
    print("4. Show timetable and monitoring status")
    print("5. Send a test WhatsApp alert")
    print("6. Exit")


def show_monitoring_status() -> None:
    section = prompt_monitor_section()
    monitor, status_text, slot = get_monitoring_decision(section_name=section)
    print(f"\nTimetable file: {TIMETABLE_FILE}")
    print(f"Selected section: {section or 'default'}")
    print(status_text)
    if slot:
        print(
            "Active slot: "
            f"{slot.get('start', '--:--')} - {slot.get('end', '--:--')} | "
            f"{slot.get('activity', 'Unknown')}"
        )
    else:
        print("No active slot right now.")
    print(f"Monitoring enabled: {'Yes' if monitor else 'No'}")
    print("Available sections:", ", ".join(get_sections().keys()))
    print("Ignored activities:", ", ".join(sorted(IGNORED_ACTIVITIES)))
    alert_delivery_status = get_alert_delivery_status()
    print(alert_delivery_status)
    webhook_url = os.getenv("ALERT_WEBHOOK_URL", "").strip()
    if is_whatsapp_cloud_api_configured():
        print("WHATSAPP_CLOUD_PHONE_NUMBER_ID is active for direct automatic delivery.")
        if env_flag("WHATSAPP_BROWSER_ALERTS", "1") and allow_browser_fallback_after_cloud_failure():
            print("Browser fallback is enabled if a WhatsApp Cloud API delivery fails.")
        else:
            print("Browser fallback is disabled, so no manual WhatsApp Web tabs are opened.")
    elif webhook_url:
        print("ALERT_WEBHOOK_URL is active for external alert delivery.")
    elif env_flag("WHATSAPP_BROWSER_ALERTS", "1"):
        print(
            "Keep WhatsApp logged in on your browser. Each alert will open a prefilled "
            "chat window or tab for manual review and send."
        )
    else:
        print("Enable WHATSAPP_BROWSER_ALERTS=1 or set ALERT_WEBHOOK_URL to deliver alerts.")
    teacher_contacts = get_teacher_recipients(section, slot)
    if teacher_contacts:
        print(
            "Teacher recipients for this lecture:",
            ", ".join(
                f"{contact['name']} ({contact['phone']})"
                for contact in teacher_contacts
            ),
        )
    else:
        print(f"Teacher recipient config file: {TEACHERS_FILE}")
    print(
        "To include a public image link in the alert payload, set ALERT_IMAGE_BASE_URL "
        "to a URL where alert images are hosted."
    )


def build_overview_payload() -> dict:
    students = load_students()
    teachers = load_teachers()
    timetable = load_timetable()
    default_section = get_default_section()
    monitoring_enabled, status_text, active_slot = get_monitoring_decision(
        section_name=default_section
    )

    return {
        "student_count": len(students),
        "faculty_count": len(teachers.get("teachers", {})),
        "section_count": len(timetable.get("sections", {})),
        "default_section": default_section,
        "model_ready": TRAINER_FILE.exists(),
        "monitoring_enabled": monitoring_enabled,
        "monitoring_status": status_text,
        "active_slot": active_slot,
        "alert_delivery": get_alert_delivery_status(),
    }


def create_web_app():
    if Flask is None:
        raise RuntimeError(
            "Flask is required for web mode. Install it with: pip install flask"
        )

    web_app = Flask(__name__, static_folder=None)

    @web_app.after_request
    def add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, OPTIONS"
        return response

    @web_app.get("/")
    def serve_index():
        return send_from_directory(BASE_DIR, "index.html")

    @web_app.get("/api/overview")
    def api_overview():
        return jsonify(build_overview_payload())

    @web_app.get("/api/students")
    def api_students():
        students = load_students()
        records = []
        for student_id, student in sorted(students.items()):
            records.append(
                {
                    "student_id": student_id,
                    "name": student.get("name", ""),
                    "guardian_name": student.get("guardian_name", ""),
                    "guardian_phone": student.get("guardian_phone", ""),
                    "course": student.get("course", ""),
                    "year": student.get("year", ""),
                    "class_name": student.get("class_name", ""),
                    "section": resolve_student_section(student)
                    or student.get("section", ""),
                    "sample_count": get_student_sample_count(student_id),
                }
            )
        return jsonify(
            {
                "count": len(records),
                "students": records,
            }
        )

    @web_app.post("/api/students")
    def api_create_student():
        payload = flask_request.get_json(silent=True) or {}
        try:
            normalized_student, student_id = normalize_student_input_payload(payload)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        students = load_students()
        students[student_id] = {
            **students.get(student_id, {}),
            **normalized_student,
        }
        save_students(students)

        return jsonify(
            {
                "ok": True,
                "message": "Student details saved successfully. You can register the face now.",
                "student": {
                    "student_id": student_id,
                    "sample_count": get_student_sample_count(student_id),
                    **students[student_id],
                },
            }
        )

    @web_app.post("/api/students/<student_id>/register-face")
    def api_register_student_face(student_id: str):
        payload = flask_request.get_json(silent=True) or {}
        students = load_students()
        student = students.get(student_id, {})
        if not student:
            return jsonify({"ok": False, "error": "Student not found."}), 404

        try:
            _, camera_index, sample_count = parse_student_registration_options(payload)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        captured_samples = capture_student_faces(
            student_id,
            student.get("name", ""),
            student.get("guardian_phone", ""),
            student.get("guardian_name", ""),
            student.get("course", ""),
            student.get("class_name", ""),
            student.get("year", ""),
            student.get("section", ""),
            samples=sample_count,
            camera_index=camera_index,
        )

        model_trained = False
        if captured_samples > 0:
            train_model()
            model_trained = True

        return jsonify(
            {
                "ok": True,
                "message": (
                    f"Captured {captured_samples} face sample(s) for {student.get('name', student_id)}."
                    if captured_samples > 0
                    else "No face samples were captured."
                ),
                "captured_samples": captured_samples,
                "model_trained": model_trained,
                "student_id": student_id,
            }
        )

    @web_app.post("/api/students/<student_id>/register-face-frame")
    def api_register_student_face_frame(student_id: str):
        payload = flask_request.get_json(silent=True) or {}
        image_payload = str(payload.get("image", "")).strip()
        target_samples = str(payload.get("target_samples", DEFAULT_CAPTURE_SAMPLES)).strip()

        try:
            target_samples_value = int(target_samples or DEFAULT_CAPTURE_SAMPLES)
        except ValueError:
            return jsonify({"ok": False, "error": "Target samples must be a valid integer."}), 400

        if target_samples_value <= 0:
            return jsonify({"ok": False, "error": "Target samples must be greater than zero."}), 400

        try:
            frame = decode_image_payload(image_payload)
            result = save_browser_face_sample(student_id, frame)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

        saved_count = int(result.get("saved_count", 0))
        return jsonify(
            {
                "ok": True,
                "saved": bool(result.get("saved")),
                "message": result.get("reason", ""),
                "saved_count": saved_count,
                "target_samples": target_samples_value,
                "remaining_samples": max(0, target_samples_value - saved_count),
                "completed": saved_count >= target_samples_value,
            }
        )

    @web_app.post("/api/train-model")
    def api_train_model():
        try:
            train_model()
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        metadata = load_training_metadata()
        return jsonify(
            {
                "ok": True,
                "message": "Model trained successfully.",
                "trained_at": metadata.get("trained_at", ""),
                "student_count": metadata.get("student_count", 0),
                "image_count": metadata.get("image_count", 0),
            }
        )

    @web_app.get("/api/faculty")
    def api_faculty():
        teachers = load_teachers()
        teacher_records = []
        for teacher_id, teacher in sorted(teachers.get("teachers", {}).items()):
            teacher_records.append(
                {
                    "teacher_id": teacher_id,
                    "name": teacher.get("name", ""),
                    "phone": teacher.get("phone", ""),
                    "subject": teacher.get("subject", ""),
                    "department": teacher.get("department", ""),
                }
            )
        return jsonify(
            {
                "count": len(teacher_records),
                "default_alert_teacher_ids": teachers.get("default_alert_teacher_ids", []),
                "faculty": teacher_records,
            }
        )

    @web_app.post("/api/faculty")
    def api_create_faculty():
        payload = flask_request.get_json(silent=True) or {}
        try:
            faculty, teacher_id, make_default = normalize_faculty_input_payload(payload)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        teachers = load_teachers()
        teachers.setdefault("teachers", {})
        teachers["teachers"][teacher_id] = faculty

        default_alert_teacher_ids = teachers.setdefault("default_alert_teacher_ids", [])
        if make_default and teacher_id not in default_alert_teacher_ids:
            default_alert_teacher_ids.append(teacher_id)
        if not make_default and teacher_id in default_alert_teacher_ids:
            default_alert_teacher_ids[:] = [
                existing_id
                for existing_id in default_alert_teacher_ids
                if existing_id != teacher_id
            ]

        write_json_file(TEACHERS_FILE, teachers)

        return jsonify(
            {
                "ok": True,
                "message": "Faculty details saved successfully.",
                "faculty": {
                    "teacher_id": teacher_id,
                    **faculty,
                    "default_alert": teacher_id in teachers.get("default_alert_teacher_ids", []),
                },
            }
        )

    @web_app.get("/api/timetable")
    def api_timetable():
        timetable = load_timetable()
        sections = timetable.get("sections", {})
        section_records = []
        for section_name, section in sorted(sections.items()):
            days = section.get("days", {})
            total_slots = sum(len(slots) for slots in days.values())
            section_records.append(
                {
                    "section": section_name,
                    "room": section.get("room", ""),
                    "teacher_ids": section.get("teacher_ids", []),
                    "total_slots": total_slots,
                    "days": days,
                }
            )
        return jsonify(
            {
                "default_section": timetable.get("default_section", ""),
                "timezone_note": timetable.get("timezone_note", ""),
                "section_count": len(section_records),
                "raw": timetable,
                "sections": section_records,
            }
        )

    @web_app.put("/api/timetable")
    def api_update_timetable():
        payload = flask_request.get_json(silent=True) or {}
        try:
            timetable = validate_timetable_payload(payload)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        write_json_file(TIMETABLE_FILE, timetable)
        return jsonify(
            {
                "ok": True,
                "message": "Timetable updated successfully.",
                "section_count": len(timetable.get("sections", {})),
                "default_section": timetable.get("default_section", ""),
            }
        )

    @web_app.post("/api/live-recognition/analyze")
    def api_live_recognition_analyze():
        payload = flask_request.get_json(silent=True) or {}
        image_payload = str(payload.get("image", "")).strip()
        raw_threshold = str(
            payload.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
        ).strip()

        try:
            confidence_threshold = float(raw_threshold or DEFAULT_CONFIDENCE_THRESHOLD)
        except ValueError:
            return jsonify({"ok": False, "error": "Confidence threshold must be numeric."}), 400

        try:
            frame = decode_image_payload(image_payload)
            analysis = analyze_frame_for_browser(frame, confidence_threshold)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

        return jsonify(analysis)

    return web_app


def run_web_server() -> None:
    web_app = create_web_app()
    host = os.getenv("CAMPUSEYE_WEB_HOST", "127.0.0.1")
    port = int(os.getenv("CAMPUSEYE_WEB_PORT", "8000"))
    print(f"Starting CampusEye web server on http://{host}:{port}")
    web_app.run(host=host, port=port, debug=False)


def main() -> None:
    ensure_directories()

    while True:
        print_menu()
        choice = input("Choose an option: ").strip()

        try:
            if choice == "1":
                (
                    student_id,
                    name,
                    guardian_name,
                    guardian_phone,
                    course,
                    class_name,
                    year,
                    section,
                ) = prompt_student_details()
                saved = capture_student_faces(
                    student_id,
                    name,
                    guardian_phone,
                    guardian_name,
                    course,
                    class_name,
                    year,
                    section,
                )
                if saved > 0:
                    print("\nTraining model with the newly captured student data...\n")
                    train_model()
                else:
                    print("\nNo face samples were captured, so automatic training was skipped.\n")
            elif choice == "2":
                train_model()
            elif choice == "3":
                recognize_faces("")
            elif choice == "4":
                show_monitoring_status()
            elif choice == "5":
                send_test_whatsapp_message()
            elif choice == "6":
                print("Exiting...")
                break
            else:
                print("Invalid choice. Please select 1, 2, 3, 4, 5 or 6.")
        except Exception as error:
            print(f"\nError: {error}\n")


if __name__ == "__main__":
    try:
        if "--web" in sys.argv:
            run_web_server()
        else:
            main()
    except KeyboardInterrupt:
        cv2.destroyAllWindows()
        sys.exit(0)
