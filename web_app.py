from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import cv2
import torch
from ultralytics import YOLO

from lpr.color import estimate_plate_color
from lpr.crnn import decode_logits, load_checkpoint
from lpr.draw import draw_label, find_chinese_font
from realtime_lpr import class_to_color, preprocess_plate_crop
from huawei_iotda_client import HuaweiIoTDAError, report_device_properties, show_message, sync_parking_state


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
DB_PATH = ROOT / "runs" / "parking_system.sqlite3"
IOT_EVENTS_PATH = ROOT / "runs" / "iot_events.jsonl"
PROVINCE_ASCII = {
    "京": "J",
    "津": "T",
    "沪": "H",
    "渝": "Y",
    "冀": "J",
    "豫": "Y",
    "云": "Y",
    "辽": "L",
    "黑": "H",
    "湘": "X",
    "皖": "W",
    "鲁": "L",
    "新": "X",
    "苏": "S",
    "浙": "Z",
    "赣": "G",
    "鄂": "E",
    "桂": "G",
    "甘": "G",
    "晋": "J",
    "蒙": "M",
    "陕": "S",
    "吉": "J",
    "闽": "F",
    "贵": "G",
    "粤": "Y",
    "青": "Q",
    "藏": "Z",
    "川": "C",
    "宁": "N",
    "琼": "Q",
}


app = FastAPI(title="基于NB-IOT的智能停车管理系统")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")


LPR_MODELS: dict[str, Any] = {}
MODEL_LOCK = threading.Lock()
IOT_EXECUTOR = ThreadPoolExecutor(max_workers=2)
RECOGNITION_EXECUTOR = ThreadPoolExecutor(max_workers=1)
pending_recognition_tasks: set[str] = set()
last_recognition_submit: dict[str, float] = {}
pending_iot_events: set[str] = set()
RECOGNITION_SUBMIT_INTERVAL = 0.8


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def rows_to_dicts(rows) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def execute(sql: str, params: tuple = ()) -> None:
    with db() as conn:
        conn.execute(sql, params)


def query_one(sql: str, params: tuple = ()) -> dict[str, Any] | None:
    with db() as conn:
        row = conn.execute(sql, params).fetchone()
    return dict(row) if row else None


def query_all(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    with db() as conn:
        return rows_to_dicts(conn.execute(sql, params).fetchall())


def parking_state_payload() -> dict[str, Any]:
    spaces = query_all("SELECT * FROM parking_spaces ORDER BY code")
    active = query_all("SELECT * FROM parking_records WHERE status='active' ORDER BY entry_time DESC")
    free = sum(1 for item in spaces if item["status"] == "free")
    occupied = sum(1 for item in spaces if item["status"] == "occupied")
    mode_row = query_one("SELECT value FROM system_settings WHERE key='recognition_mode'")
    return {
        "updated_at": now_text(),
        "recognition_mode": mode_row["value"] if mode_row else "entry",
        "free_count": free,
        "occupied_count": occupied,
        "total_spaces": len(spaces),
        "spaces": spaces,
        "active": active,
    }


def current_recognition_mode() -> str:
    row = query_one("SELECT value FROM system_settings WHERE key='recognition_mode'")
    return row["value"] if row else "entry"


def plate_for_huawei(plate: str) -> str:
    plate = normalize_plate(plate)
    if not plate:
        return ""
    # Current deployment is in Wuhan. Older model/checkpoint output may use
    # leading "E" as a safe ASCII replacement for "鄂"; cloud/OLED should show
    # the actual province character.
    if plate.startswith("E"):
        return "鄂" + plate[1:]
    return plate

def build_huawei_sync_payload(
    event: str,
    plate: str,
    space_code: str | None,
    fee: float = 0.0,
    bill_status: str = "none",
) -> dict[str, Any]:
    spaces = query_all("SELECT status FROM parking_spaces ORDER BY code")
    occupied = sum(1 for item in spaces if item["status"] == "occupied")
    total = len(spaces)
    return {
        "total_spaces": total,
        "free_count": total - occupied,
        "occupied_count": occupied,
        "fee": int(round(float(fee or 0))),
        "last_event": event,
        "recognition_mode": current_recognition_mode(),
        "last_space": space_code or "",
        "last_plate": plate_for_huawei(plate),
        "bill_status": bill_status,
        "server_time": now_text(),
    }


def submit_huawei_update(event: str, payload: dict[str, Any]) -> None:
    key = f"{event}:{payload.get('last_plate', '')}:{payload.get('server_time', '')}"
    if key in pending_iot_events:
        return
    pending_iot_events.add(key)

    def worker() -> None:
        try:
            report_device_properties(payload)
        except HuaweiIoTDAError as exc:
            print(f"Huawei IoTDA property report skipped: {exc}")
        except Exception as exc:
            print(f"Huawei IoTDA property report failed: {exc}")

        try:
            sync_parking_state(payload)
            if event == "entry":
                show_message("Welcome", payload["last_plate"], "welcome", 5)
            elif event == "exit":
                show_message("Goodbye", payload["last_plate"], "goodbye", 5)
        except HuaweiIoTDAError as exc:
            print(f"Huawei IoTDA skipped: {exc}")
        except Exception as exc:
            print(f"Huawei IoTDA push failed: {exc}")
        finally:
            pending_iot_events.discard(key)

    IOT_EXECUTOR.submit(worker)


def append_iot_event(event_type: str, payload: dict[str, Any]) -> None:
    IOT_EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "event": event_type,
        "created_at": now_text(),
        "payload": payload,
        "state": parking_state_payload(),
    }
    with IOT_EVENTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def init_db() -> None:
    with db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS parking_spaces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code TEXT NOT NULL UNIQUE,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                plate TEXT,
                sensor_state INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                phone TEXT,
                balance REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS vehicles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate TEXT NOT NULL UNIQUE,
                user_id INTEGER,
                color TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS parking_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate TEXT NOT NULL,
                space_code TEXT,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                minutes INTEGER,
                fee REAL,
                status TEXT NOT NULL,
                source TEXT NOT NULL,
                entry_snapshot TEXT,
                exit_snapshot TEXT
            );

            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                plate TEXT,
                amount REAL NOT NULL,
                kind TEXT NOT NULL,
                note TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS system_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS recognition_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate TEXT NOT NULL,
                color TEXT,
                confidence REAL,
                camera TEXT,
                action TEXT NOT NULL,
                stable INTEGER NOT NULL,
                message TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        existing = conn.execute("SELECT COUNT(*) AS total FROM parking_spaces").fetchone()["total"]
        if existing == 0:
            spaces = [(f"V{i:02d}", "virtual", "free", 0, now_text()) for i in range(1, 31)]
            conn.executemany(
                "INSERT INTO parking_spaces(code, kind, status, sensor_state, updated_at) VALUES (?, ?, ?, ?, ?)",
                spaces,
            )
        normalize_virtual_spaces(conn)
        defaults = {
            "free_minutes": "15",
            "hourly_rate": "5",
            "daily_cap": "60",
            "recognition_window": "10",
            "recognition_min_votes": "4",
            "recognition_cooldown_seconds": "180",
            "recognition_mode": "entry",
        }
        for key, value in defaults.items():
            conn.execute(
                "INSERT OR IGNORE INTO system_settings(key, value) VALUES (?, ?)",
                (key, value),
            )


def normalize_virtual_spaces(conn: sqlite3.Connection) -> None:
    now = now_text()
    for old_code, new_code in [("G01", "V01"), ("G02", "V02"), ("U01", "V01"), ("U02", "V02"), ("U03", "V03")]:
        old_row = conn.execute("SELECT * FROM parking_spaces WHERE code=?", (old_code,)).fetchone()
        if not old_row:
            continue
        new_row = conn.execute("SELECT * FROM parking_spaces WHERE code=?", (new_code,)).fetchone()
        if new_row:
            target_code = new_code
            if old_row["status"] != "free" or old_row["plate"]:
                if new_row["status"] != "free" or new_row["plate"]:
                    free_row = conn.execute(
                        """
                        SELECT code FROM parking_spaces
                        WHERE code LIKE 'V__' AND status='free' AND plate IS NULL AND code<>?
                        ORDER BY code
                        LIMIT 1
                        """,
                        (new_code,),
                    ).fetchone()
                    if free_row:
                        target_code = free_row["code"]
                conn.execute(
                    "UPDATE parking_spaces SET status=?, plate=?, kind='virtual', sensor_state=0, updated_at=? WHERE code=?",
                    (old_row["status"], old_row["plate"], now, target_code),
                )
            conn.execute("UPDATE parking_records SET space_code=? WHERE space_code=?", (target_code, old_code))
            conn.execute("DELETE FROM parking_spaces WHERE code=?", (old_code,))
        else:
            conn.execute(
                "UPDATE parking_spaces SET code=?, kind='virtual', sensor_state=0, updated_at=? WHERE code=?",
                (new_code, now, old_code),
            )
            conn.execute("UPDATE parking_records SET space_code=? WHERE space_code=?", (new_code, old_code))
    for i in range(1, 31):
        code = f"V{i:02d}"
        conn.execute(
            """
            INSERT OR IGNORE INTO parking_spaces(code, kind, status, sensor_state, updated_at)
            VALUES (?, 'virtual', 'free', 0, ?)
            """,
            (code, now),
        )
        conn.execute("UPDATE parking_spaces SET kind='virtual', sensor_state=0 WHERE code=?", (code,))
    conn.execute(
        """
        DELETE FROM parking_spaces
        WHERE code NOT IN (
            'V01','V02','V03','V04','V05','V06','V07','V08','V09','V10',
            'V11','V12','V13','V14','V15','V16','V17','V18','V19','V20',
            'V21','V22','V23','V24','V25','V26','V27','V28','V29','V30'
        )
          AND status='free' AND plate IS NULL
        """
    )


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    threading.Thread(target=warmup_lpr_models, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


def setting_number(key: str, default: float) -> float:
    row = query_one("SELECT value FROM system_settings WHERE key=?", (key,))
    if not row:
        return default
    try:
        return float(row["value"])
    except ValueError:
        return default


def calculate_fee(entry_time: str, exit_time: str | None = None) -> tuple[int, float]:
    start = datetime.strptime(entry_time, "%Y-%m-%d %H:%M:%S")
    end = datetime.strptime(exit_time or now_text(), "%Y-%m-%d %H:%M:%S")
    minutes = max(0, math.ceil((end - start).total_seconds() / 60))
    free_minutes = setting_number("free_minutes", 15)
    hourly_rate = setting_number("hourly_rate", 5)
    daily_cap = setting_number("daily_cap", 60)
    if minutes <= free_minutes:
        return minutes, 0.0
    billable_hours = math.ceil((minutes - free_minutes) / 60)
    fee = min(billable_hours * hourly_rate, daily_cap)
    return minutes, float(fee)


def normalize_plate(plate: str) -> str:
    return plate.strip().upper().replace(" ", "")


def validate_plate_length(plate: str, color: str | None) -> tuple[bool, str]:
    plate = normalize_plate(plate)
    if color == "blue" and len(plate) != 7:
        return False, "蓝牌必须是 7 位"
    if color == "green" and len(plate) != 8:
        return False, "绿牌必须是 8 位"
    if color in {None, "", "unknown"} and len(plate) not in {7, 8}:
        return False, "车牌长度必须是 7 位或 8 位"
    return True, ""


def active_record(plate: str) -> dict[str, Any] | None:
    return query_one(
        "SELECT * FROM parking_records WHERE plate=? AND status='active' ORDER BY id DESC LIMIT 1",
        (plate,),
    )


def first_free_space(prefer: str | None = None) -> str | None:
    if prefer:
        row = query_one("SELECT code FROM parking_spaces WHERE code=? AND status='free'", (prefer,))
        if row:
            return row["code"]
    row = query_one(
        """
        SELECT code FROM parking_spaces
        WHERE status='free'
        ORDER BY code
        LIMIT 1
        """
    )
    return row["code"] if row else None


def ensure_vehicle(plate: str, color: str | None = None) -> None:
    with db() as conn:
        conn.execute(
            """
            INSERT INTO vehicles(plate, color, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(plate) DO UPDATE SET color=COALESCE(excluded.color, vehicles.color)
            """,
            (plate, color, now_text()),
        )


def enter_vehicle(plate: str, source: str, color: str | None = None, space_code: str | None = None) -> dict[str, Any]:
    plate = normalize_plate(plate)
    if not plate:
        raise HTTPException(400, "车牌不能为空")
    valid, message = validate_plate_length(plate, color)
    if not valid:
        raise HTTPException(400, message)
    if active_record(plate):
        raise HTTPException(409, f"{plate} 已在场内")
    space = first_free_space(space_code)
    if not space:
        raise HTTPException(409, "暂无空闲车位")
    ensure_vehicle(plate, color)
    with db() as conn:
        conn.execute(
            """
            INSERT INTO parking_records(plate, space_code, entry_time, status, source)
            VALUES (?, ?, ?, 'active', ?)
            """,
            (plate, space, now_text(), source),
        )
        conn.execute(
            "UPDATE parking_spaces SET status='occupied', plate=?, updated_at=? WHERE code=?",
            (plate, now_text(), space),
        )
    result = {"plate": plate, "space_code": space, "status": "active"}
    append_iot_event("vehicle_entry", {**result, "source": source, "color": color})
    submit_huawei_update(
        "entry",
        build_huawei_sync_payload("entry", plate, space, fee=0, bill_status="free"),
    )
    return result


def exit_vehicle(plate: str, source: str) -> dict[str, Any]:
    plate = normalize_plate(plate)
    record = active_record(plate)
    if not record:
        raise HTTPException(404, f"{plate} 当前不在场")
    exit_time = now_text()
    minutes, fee = calculate_fee(record["entry_time"], exit_time)
    vehicle = query_one("SELECT user_id FROM vehicles WHERE plate=?", (plate,))
    user_id = vehicle["user_id"] if vehicle else None
    with db() as conn:
        conn.execute(
            """
            UPDATE parking_records
            SET exit_time=?, minutes=?, fee=?, status='finished', source=source || '+' || ?
            WHERE id=?
            """,
            (exit_time, minutes, fee, source, record["id"]),
        )
        if record["space_code"]:
            conn.execute(
                "UPDATE parking_spaces SET status='free', plate=NULL, updated_at=? WHERE code=?",
                (now_text(), record["space_code"]),
            )
        if user_id:
            conn.execute("UPDATE users SET balance=balance-? WHERE id=?", (fee, user_id))
            conn.execute(
                """
                INSERT INTO transactions(user_id, plate, amount, kind, note, created_at)
                VALUES (?, ?, ?, 'parking_fee', ?, ?)
                """,
                (user_id, plate, -fee, f"停车扣费 {minutes} 分钟", now_text()),
            )
    result = {"plate": plate, "space_code": record["space_code"], "minutes": minutes, "fee": fee, "status": "finished"}
    append_iot_event("vehicle_exit", {**result, "source": source, "space_code": record["space_code"]})
    submit_huawei_update(
        "exit",
        build_huawei_sync_payload("exit", plate, record["space_code"], fee=fee, bill_status="paid"),
    )
    return result


class EntryRequest(BaseModel):
    plate: str
    color: str | None = None
    space_code: str | None = None
    source: str = "manual"


class ExitRequest(BaseModel):
    plate: str
    source: str = "manual"


class UserRequest(BaseModel):
    name: str
    phone: str | None = None
    plate: str | None = None
    balance: float = 0


class BindPlateRequest(BaseModel):
    user_id: int
    plate: str
    color: str | None = None


class RechargeRequest(BaseModel):
    user_id: int
    amount: float


class SpaceUpdateRequest(BaseModel):
    status: str


class RecognitionModeRequest(BaseModel):
    mode: str


class RecognitionRequest(BaseModel):
    plate: str
    color: str | None = None
    confidence: float = 0.0
    camera: str = "入口摄像头"
    action: str = "entry"


recognition_buffers: dict[str, deque[tuple[float, str, str | None, float]]] = {}
last_stable_action: dict[tuple[str, str], float] = {}


def default_crnn_path() -> Path:
    batch3 = ROOT / "runs" / "crnn" / "ccpd_crnn_real_green_batch3" / "best.pt"
    real_green = ROOT / "runs" / "crnn" / "ccpd_crnn_real_green" / "best.pt"
    green_balanced = ROOT / "runs" / "crnn" / "ccpd_crnn_green_balanced" / "best.pt"
    base = ROOT / "runs" / "crnn" / "ccpd_crnn" / "best.pt"
    for path in [batch3, real_green, green_balanced, base]:
        if path.exists():
            return path
    return real_green


def load_lpr_models(yolo_path: str | None = None, crnn_path: str | None = None, device: str | None = None):
    yolo = str(Path(yolo_path) if yolo_path else ROOT / "runs" / "detect" / "runs" / "yolo" / "ccpd_plate" / "weights" / "best.pt")
    crnn = str(Path(crnn_path) if crnn_path else default_crnn_path())
    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = f"{yolo}|{crnn}|{selected_device}"
    if key not in LPR_MODELS:
        with MODEL_LOCK:
            if key not in LPR_MODELS:
                detector = YOLO(yolo)
                recognizer, charset, image_size, _ = load_checkpoint(crnn, torch.device(selected_device))
                recognizer.eval()
                LPR_MODELS[key] = {
                    "detector": detector,
                    "recognizer": recognizer,
                    "charset": charset,
                    "image_size": image_size,
                    "device": selected_device,
                    "font_path": find_chinese_font(),
                }
    return LPR_MODELS[key]


def warmup_lpr_models() -> None:
    try:
        models = load_lpr_models()
        dummy_frame = torch.zeros((640, 640, 3), dtype=torch.uint8).numpy()
        models["detector"].predict(
            dummy_frame,
            imgsz=640,
            conf=0.35,
            device=models["device"],
            verbose=False,
        )
        width, height = models["image_size"]
        dummy_text = torch.zeros((1, 1, height, width), dtype=torch.float32, device=models["device"])
        with torch.no_grad():
            models["recognizer"](dummy_text)
        if models["device"] == "cuda":
            torch.cuda.synchronize()
    except Exception as exc:
        print(f"LPR warmup skipped: {exc}")


def recognize_crop(model_pack: dict[str, Any], crop, preprocess: str) -> str:
    if crop.size == 0:
        return ""
    crop = preprocess_plate_crop(crop, preprocess)
    gray = cv2.cvtColor(cv2.resize(crop, model_pack["image_size"]), cv2.COLOR_BGR2GRAY).astype("float32") / 255.0
    tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).to(model_pack["device"])
    with torch.no_grad():
        logits = model_pack["recognizer"](tensor)
    return decode_logits(logits, model_pack["charset"])[0]


def observe_recognition(req: RecognitionRequest) -> dict[str, Any]:
    plate = normalize_plate(req.plate)
    if not plate:
        raise HTTPException(400, "识别车牌不能为空")
    valid, invalid_message = validate_plate_length(plate, req.color)
    if not valid:
        message = f"无效识别 {plate}：{invalid_message}"
        execute(
            """
            INSERT INTO recognition_events(plate, color, confidence, camera, action, stable, message, created_at)
            VALUES (?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (plate, req.color, req.confidence, req.camera, req.action, message, now_text()),
        )
        return {"stable": False, "plate": plate, "votes": 0, "message": message, "invalid": True}
    window = int(setting_number("recognition_window", 10))
    min_votes = int(setting_number("recognition_min_votes", 4))
    cooldown = setting_number("recognition_cooldown_seconds", 180)
    key = f"{req.camera}:{req.action}"
    buf = recognition_buffers.setdefault(key, deque(maxlen=max(1, window)))
    buf.append((time.time(), plate, req.color, req.confidence))
    counts = Counter(item[1] for item in buf)
    stable_plate, votes = counts.most_common(1)[0]
    stable = stable_plate == plate and votes >= min_votes
    message = f"暂存识别 {plate}，票数 {votes}/{min_votes}"
    result: dict[str, Any] = {"stable": stable, "plate": plate, "votes": votes, "message": message}
    if stable:
        action_key = (req.action, stable_plate)
        last_time = last_stable_action.get(action_key, 0)
        if time.time() - last_time < cooldown:
            message = f"{stable_plate} 已在冷却期，忽略重复识别"
        else:
            try:
                if req.action == "entry":
                    result["parking"] = enter_vehicle(stable_plate, "recognition", req.color)
                    message = f"{stable_plate} 稳定识别，已自动入场"
                elif req.action == "exit":
                    result["parking"] = exit_vehicle(stable_plate, "recognition")
                    message = f"{stable_plate} 稳定识别，已自动出场"
                else:
                    raise HTTPException(400, "action 只能是 entry 或 exit")
                last_stable_action[action_key] = time.time()
                buf.clear()
            except HTTPException as exc:
                message = str(exc.detail)
    execute(
        """
        INSERT INTO recognition_events(plate, color, confidence, camera, action, stable, message, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (plate, req.color, req.confidence, req.camera, req.action, 1 if stable else 0, message, now_text()),
    )
    result["message"] = message
    return result


def submit_recognition_observation(req: RecognitionRequest) -> None:
    key = f"{req.camera}:{req.action}:{normalize_plate(req.plate)}"
    current_time = time.time()
    last_time = last_recognition_submit.get(key, 0)
    if current_time - last_time < RECOGNITION_SUBMIT_INTERVAL:
        return
    if key in pending_recognition_tasks:
        return
    last_recognition_submit[key] = current_time
    pending_recognition_tasks.add(key)

    def worker() -> None:
        try:
            observe_recognition(req)
        except HTTPException:
            pass
        except Exception as exc:
            print(f"Recognition observation failed: {exc}")
        finally:
            pending_recognition_tasks.discard(key)

    RECOGNITION_EXECUTOR.submit(worker)


@app.get("/api/dashboard")
def dashboard():
    spaces = query_all("SELECT * FROM parking_spaces ORDER BY code")
    active = query_all("SELECT * FROM parking_records WHERE status='active' ORDER BY entry_time DESC")
    today = datetime.now().strftime("%Y-%m-%d")
    finished_today = query_all(
        "SELECT * FROM parking_records WHERE status='finished' AND exit_time LIKE ? ORDER BY exit_time DESC",
        (f"{today}%",),
    )
    occupied = sum(1 for item in spaces if item["status"] == "occupied")
    revenue = sum(float(item["fee"] or 0) for item in finished_today)
    return {
        "title": "基于NB-IOT的智能停车管理系统",
        "spaces": spaces,
        "active": active,
        "finished_today": finished_today[:20],
        "stats": {
            "total_spaces": len(spaces),
            "occupied": occupied,
            "free": len(spaces) - occupied,
            "active_vehicles": len(active),
            "today_exits": len(finished_today),
            "today_revenue": round(revenue, 2),
        },
    }


@app.get("/api/spaces")
def spaces():
    return query_all("SELECT * FROM parking_spaces ORDER BY code")


@app.get("/api/iot/state")
def iot_state():
    return parking_state_payload()


@app.get("/api/recognition/mode")
def get_recognition_mode():
    row = query_one("SELECT value FROM system_settings WHERE key='recognition_mode'")
    return {"mode": row["value"] if row else "entry"}


@app.patch("/api/recognition/mode")
def update_recognition_mode(req: RecognitionModeRequest):
    if req.mode not in {"entry", "exit"}:
        raise HTTPException(400, "mode 只能是 entry 或 exit")
    execute(
        """
        INSERT INTO system_settings(key, value)
        VALUES ('recognition_mode', ?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value
        """,
        (req.mode,),
    )
    append_iot_event("recognition_mode", {"mode": req.mode})
    return {"mode": req.mode}


@app.patch("/api/spaces/{code}")
def update_space(code: str, req: SpaceUpdateRequest):
    if req.status not in {"free", "occupied", "maintenance"}:
        raise HTTPException(400, "状态只能是 free / occupied / maintenance")
    execute(
        "UPDATE parking_spaces SET status=?, plate=CASE WHEN ?='free' THEN NULL ELSE plate END, updated_at=? WHERE code=?",
        (req.status, req.status, now_text(), code),
    )
    append_iot_event("space_manual_update", {"code": code, "status": req.status})
    return {"ok": True}


@app.post("/api/parking/entry")
def manual_entry(req: EntryRequest):
    return enter_vehicle(req.plate, req.source, req.color, req.space_code)


@app.post("/api/parking/exit")
def manual_exit(req: ExitRequest):
    return exit_vehicle(req.plate, req.source)


@app.post("/api/parking/clear")
def clear_parking():
    active = query_all("SELECT plate FROM parking_records WHERE status='active'")
    results = []
    for record in active:
        try:
            results.append(exit_vehicle(record["plate"], "clear"))
        except HTTPException as exc:
            results.append({"plate": record["plate"], "error": exc.detail})
    execute("UPDATE parking_spaces SET status='free', plate=NULL, updated_at=?", (now_text(),))
    return {"cleared": len(active), "results": results}


@app.get("/api/records")
def records(plate: str | None = None):
    if plate:
        return query_all(
            "SELECT * FROM parking_records WHERE plate=? ORDER BY id DESC LIMIT 100",
            (normalize_plate(plate),),
        )
    return query_all("SELECT * FROM parking_records ORDER BY id DESC LIMIT 100")


@app.delete("/api/records/{record_id}")
def delete_record(record_id: int):
    record = query_one("SELECT * FROM parking_records WHERE id=?", (record_id,))
    if not record:
        raise HTTPException(404, "停车记录不存在")
    if record["status"] == "active":
        raise HTTPException(400, "在场记录不能直接删除，请先执行出场或清场")
    execute("DELETE FROM parking_records WHERE id=?", (record_id,))
    append_iot_event("parking_record_delete", {"record_id": record_id, "plate": record["plate"]})
    return {"ok": True, "deleted": record_id}


@app.post("/api/users")
def create_user(req: UserRequest):
    with db() as conn:
        cur = conn.execute(
            "INSERT INTO users(name, phone, balance, created_at) VALUES (?, ?, ?, ?)",
            (req.name, req.phone, req.balance, now_text()),
        )
        user_id = cur.lastrowid
        if req.balance:
            conn.execute(
                "INSERT INTO transactions(user_id, amount, kind, note, created_at) VALUES (?, ?, 'recharge', '开户充值', ?)",
                (user_id, req.balance, now_text()),
            )
        if req.plate:
            conn.execute(
                """
                INSERT INTO vehicles(plate, user_id, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(plate) DO UPDATE SET user_id=excluded.user_id
                """,
                (normalize_plate(req.plate), user_id, now_text()),
            )
    return {"id": user_id, "ok": True}


@app.get("/api/users")
def users():
    return query_all("SELECT * FROM users ORDER BY id DESC")


@app.post("/api/users/bind-plate")
def bind_plate(req: BindPlateRequest):
    user = query_one("SELECT * FROM users WHERE id=?", (req.user_id,))
    if not user:
        raise HTTPException(404, "用户不存在")
    ensure_vehicle(normalize_plate(req.plate), req.color)
    execute("UPDATE vehicles SET user_id=?, color=COALESCE(?, color) WHERE plate=?", (req.user_id, req.color, normalize_plate(req.plate)))
    return {"ok": True}


@app.post("/api/users/recharge")
def recharge(req: RechargeRequest):
    if req.amount <= 0:
        raise HTTPException(400, "充值金额必须大于 0")
    with db() as conn:
        conn.execute("UPDATE users SET balance=balance+? WHERE id=?", (req.amount, req.user_id))
        conn.execute(
            "INSERT INTO transactions(user_id, amount, kind, note, created_at) VALUES (?, ?, 'recharge', '用户充值', ?)",
            (req.user_id, req.amount, now_text()),
        )
    return {"ok": True}


@app.get("/api/user-portal/{plate}")
def user_portal(plate: str):
    plate = normalize_plate(plate)
    vehicle = query_one(
        """
        SELECT vehicles.*, users.name, users.phone, users.balance
        FROM vehicles LEFT JOIN users ON users.id=vehicles.user_id
        WHERE vehicles.plate=?
        """,
        (plate,),
    )
    records = query_all("SELECT * FROM parking_records WHERE plate=? ORDER BY id DESC LIMIT 50", (plate,))
    return {"vehicle": vehicle, "records": records, "active": active_record(plate)}


def error_frame(message: str):
    frame = 255 * torch.ones((360, 640, 3), dtype=torch.uint8).numpy()
    cv2.putText(frame, message[:42], (36, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
    ok, jpg = cv2.imencode(".jpg", frame)
    if ok:
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"


def camera_stream(camera: int, action: str, camera_name: str, imgsz: int, conf: float, green_preprocess: str):
    def open_capture():
        capture = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    cap = open_capture()
    if not cap.isOpened():
        yield from error_frame(f"Cannot open camera {camera}")
        return
    try:
        models = load_lpr_models()
    except Exception as exc:
        cap.release()
        yield from error_frame(f"Model load failed: {exc}")
        return
    frame_index = 0
    read_failures = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                read_failures += 1
                if read_failures >= 10:
                    print(f"Camera read failed {read_failures} times, reopening camera {camera}")
                    cap.release()
                    time.sleep(0.4)
                    cap = open_capture()
                    read_failures = 0
                    if not cap.isOpened():
                        yield from error_frame(f"Cannot reopen camera {camera}")
                        return
                else:
                    time.sleep(0.05)
                continue
            read_failures = 0
            frame_index += 1
            try:
                result = models["detector"].predict(
                    frame,
                    imgsz=imgsz,
                    conf=conf,
                    device=models["device"],
                    verbose=False,
                )[0]
                if result.boxes is not None:
                    for box in result.boxes:
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].detach().cpu().tolist()]
                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(frame.shape[1] - 1, x2)
                        y2 = min(frame.shape[0] - 1, y2)
                        crop = frame[y1:y2, x1:x2]
                        cls_id = int(box.cls[0].item()) if box.cls is not None else None
                        color_name = class_to_color(cls_id)
                        hsv_color = estimate_plate_color(crop)
                        if color_name == "unknown" and hsv_color != "unknown":
                            color_name = hsv_color
                        preprocess = green_preprocess if color_name == "green" else "none"
                        text = recognize_crop(models, crop, preprocess)
                        confidence = float(box.conf[0].item()) if box.conf is not None else 0.0
                        valid_text, _ = validate_plate_length(text, color_name)
                        if text and valid_text and frame_index % 2 == 0:
                            submit_recognition_observation(
                                RecognitionRequest(
                                    plate=text,
                                    color=color_name,
                                    confidence=confidence,
                                    camera=camera_name,
                                    action=action,
                                )
                            )
                        draw_color = (0, 190, 0) if color_name == "green" else (255, 0, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), draw_color, 2)
                        draw_label(frame, text or color_name, x1, y1, draw_color, models["font_path"])
            except Exception as exc:
                cv2.putText(
                    frame,
                    f"Recognition error: {exc}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
            ok, jpg = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
    except GeneratorExit:
        pass
    except Exception as exc:
        print(f"Camera stream stopped unexpectedly: {exc}")
    finally:
        cap.release()


@app.get("/video_feed")
def video_feed(
    camera: int = 1,
    action: str = "entry",
    camera_name: str = "入口摄像头",
    imgsz: int = 640,
    conf: float = 0.35,
    green_preprocess: str = "green",
):
    return StreamingResponse(
        camera_stream(camera, action, camera_name, imgsz, conf, green_preprocess),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/recognition/events")
def recognition_events():
    return query_all("SELECT * FROM recognition_events ORDER BY id DESC LIMIT 50")


@app.get("/api/settings")
def settings():
    return query_all("SELECT key, value FROM system_settings ORDER BY key")


@app.post("/api/settings")
def update_settings(payload: dict[str, str]):
    with db() as conn:
        for key, value in payload.items():
            conn.execute(
                "INSERT INTO system_settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    init_db()
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=False)
