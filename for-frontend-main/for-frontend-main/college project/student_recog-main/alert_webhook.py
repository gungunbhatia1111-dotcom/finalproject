import json
import os
from datetime import datetime
from pathlib import Path
from typing import Iterable

from flask import Flask, jsonify, request


app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ALERT_EVENTS_FILE = DATA_DIR / "alert_webhook_events.jsonl"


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


def split_phone_numbers(value) -> list[str]:
    if isinstance(value, list):
        raw_values = value
    else:
        raw_values = str(value or "").split(",")

    phone_numbers = []
    for raw_value in raw_values:
        phone = str(raw_value or "").strip()
        if phone:
            phone_numbers.append(phone)
    return phone_numbers


def normalize_phone_number(phone: str) -> str:
    digits = "".join(character for character in str(phone or "") if character.isdigit())
    if not digits:
        return ""
    if str(phone).strip().startswith("+"):
        return f"+{digits}"
    if len(digits) == 10:
        return f"+91{digits}"
    return f"+{digits}"


def dedupe_contacts(contacts: Iterable[dict]) -> list[dict]:
    unique_contacts = []
    seen = set()
    for contact in contacts:
        phone = normalize_phone_number(contact.get("phone", ""))
        if not phone or phone in seen:
            continue
        seen.add(phone)
        clean_contact = dict(contact)
        clean_contact["phone"] = phone
        unique_contacts.append(clean_contact)
    return unique_contacts


def build_parent_contacts(payload: dict) -> list[dict]:
    contacts = []

    source_contacts = payload.get("parent_recipients")
    if not isinstance(source_contacts, list):
        source_contacts = payload.get("parent_contacts")

    if isinstance(source_contacts, list):
        for contact in source_contacts:
            if not isinstance(contact, dict):
                continue
            contacts.append(
                {
                    "name": contact.get("name", "Parent/Guardian"),
                    "phone": contact.get("phone", ""),
                    "role": "parent",
                }
            )

    guardian_phone = payload.get("guardian_phone", "")
    for phone in split_phone_numbers(guardian_phone):
        contacts.append(
            {
                "name": "Parent/Guardian",
                "phone": phone,
                "role": "parent",
            }
        )

    return dedupe_contacts(contacts)


def build_teacher_contacts(payload: dict) -> list[dict]:
    contacts = []
    source_contacts = payload.get("teacher_recipients")
    if not isinstance(source_contacts, list):
        source_contacts = payload.get("teacher_contacts")

    if isinstance(source_contacts, list):
        for contact in source_contacts:
            if not isinstance(contact, dict):
                continue
            contacts.append(
                {
                    "name": contact.get("name", "Faculty"),
                    "phone": contact.get("phone", ""),
                    "role": "teacher",
                }
            )
    return dedupe_contacts(contacts)


def append_alert_event(event: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with ALERT_EVENTS_FILE.open("a", encoding="utf-8") as file_handle:
        file_handle.write(json.dumps(event, ensure_ascii=True) + "\n")


@app.get("/")
def healthcheck():
    return jsonify(
        {
            "status": "ok",
            "service": "student-alert-webhook",
            "delivery_provider": "none",
            "message_delivery_enabled": False,
            "log_file": str(ALERT_EVENTS_FILE),
            "env_file_loaded": (BASE_DIR / ".env").exists(),
        }
    )


@app.post("/alert")
def alert():
    payload = request.get_json(silent=True) or {}

    parent_contacts = build_parent_contacts(payload) if env_flag("SEND_PARENT_ALERTS", "1") else []
    teacher_contacts = build_teacher_contacts(payload) if env_flag("SEND_TEACHER_ALERTS", "1") else []

    event = {
        "received_at": datetime.now().isoformat(timespec="seconds"),
        "student_id": payload.get("student_id", ""),
        "student_name": payload.get("student_name", ""),
        "parent_contacts": parent_contacts,
        "teacher_contacts": teacher_contacts,
        "parent_message": payload.get("parent_message") or payload.get("message") or "Student alert",
        "teacher_message": payload.get("teacher_message") or payload.get("message") or "Student alert",
        "payload": payload,
    }
    append_alert_event(event)

    return jsonify(
        {
            "status": "queued",
            "delivery_provider": "none",
            "student_id": payload.get("student_id", ""),
            "student_name": payload.get("student_name", ""),
            "parent_contact_count": len(parent_contacts),
            "teacher_contact_count": len(teacher_contacts),
            "log_file": str(ALERT_EVENTS_FILE),
        }
    )


if __name__ == "__main__":
    host = os.getenv("ALERT_WEBHOOK_HOST", "127.0.0.1")
    port = int(os.getenv("ALERT_WEBHOOK_PORT", "5000"))
    app.run(host=host, port=port, debug=False)
