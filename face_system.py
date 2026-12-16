#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
سیستم تشخیص چهره — نسخه ۳ (روان + تشخیص فعالیت)
------------------------------------------------------------------
ارتقاهای این نسخه نسبت به قبل:
  • تشخیص چهره با MediaPipe (BlazeFace) — از زاویه‌ها و فاصله‌های مختلف هم کار می‌کند،
    نه فقط روبه‌رو. (fallback دارد: --detector hog)
  • ترکینگ مقاوم به جابه‌جایی سریع: پیش‌بینی حرکت (velocity) + تطبیق هم‌زمانِ مکان و embedding
    با الگوریتم Hungarian، و حافظه‌ی «گمشده» برای احیای هویت بعد از برگشتن به قاب.
  • ساخت کد جدید فقط بعد از تأیید چندفریمی — یک فریم بد یا زاویه‌ی بد دیگر کد تکراری نمی‌سازد.
  • اجرای روان: embedding سنگین فقط وقتی لازم است محاسبه می‌شود (نه هر فریم)،
    بافر دوربین روی تازه‌ترین فریم تنظیم می‌شود و UI حداکثر با نرخ ۲۵fps رسم می‌کند.
  • حالت‌های چهره از تحلیل کل صورت: احساسات، چشم بسته، جهت نگاه، آب‌خوردن (ماژول activities).
  • رابط گرافیکی (UI) با اجرای ساده‌ی برنامه فعال می‌شود؛ حالت قدیمی کنسولی: --cli

اجرا:
    python face_system.py                     # رابط گرافیکی + وبکم
    python face_system.py --cli               # حالت کنسولی قدیمی (پنجره OpenCV)
    python face_system.py --camera 1 --cli
    python face_system.py --image photo.jpg --output out.jpg
    python face_system.py --video in.mp4 --output out.mp4
    python face_system.py --list              # افراد شناخته‌شده
    python face_system.py --reset-db          # شروع از صفر
    python face_system.py --detector hog --cli
"""

import argparse
import os
import sys
import threading
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import cv2
import numpy as np

try:
    import face_recognition
except ImportError:
    # ایمپورت ماژول (مثلاً تست‌های دیتابیس) نباید به dlib وابسته باشد؛
    # خطای نصب‌نشدن فقط وقتی داده می‌شود که موتور تشخیص واقعاً لازمش داشته باشد.
    face_recognition = None


def _require_face_recognition():
    if face_recognition is None:
        print("خطا: کتابخانه face_recognition نصب نیست. اجرا کن:  pip install -r requirements.txt")
        sys.exit(1)

try:
    from scipy.optimize import linear_sum_assignment
except Exception:
    linear_sum_assignment = None

from activities import (EMOTION_THRESHOLDS, FaceStateTracker, HandDetector,
                        blendshape_emotion_scores, hand_near_mouth, mouth_features)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(BASE_DIR, "data", "faces.json")
MP_MODEL = os.path.join(BASE_DIR, "models", "face_landmarker.task")

COLORS_BGR = [
    (80, 200, 120), (255, 180, 60), (200, 120, 255), (60, 200, 255),
    (255, 120, 180), (120, 255, 220), (180, 180, 255), (255, 220, 100),
    (100, 160, 255), (220, 140, 255), (90, 255, 180), (255, 160, 90),
]
CANDIDATE_BGR = (170, 180, 190)


def color_for_code(code: str):
    try:
        n = int(code.split("-")[-1])
    except Exception:
        n = sum(ord(c) for c in code)
    return COLORS_BGR[(n - 1) % len(COLORS_BGR)]


def now_iso():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ----------------------------------------------------------------------------
# دیتابیس افراد: کد ثابت + نمونه‌های چهره
# ----------------------------------------------------------------------------
class FaceDatabase:
    def __init__(self, path: str):
        self.path = path
        self.persons = []
        self.next_id = 1
        # قفل برای دسترسی امن هم‌زمان UI (حذف/ادغام) و موتور (تشخیص) به دیتابیس
        self._lock = threading.RLock()
        self.load()

    def load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    import json
                    data = json.load(f)
                self.persons = data.get("persons", [])
                self.next_id = int(data.get("next_id", len(self.persons) + 1))
                for p in self.persons:
                    try:
                        self.next_id = max(self.next_id, int(p["code"].split("-")[-1]) + 1)
                    except Exception:
                        pass
            except Exception as e:
                print(f"[هشدار] خواندن دیتابیس ناموفق بود، از صفر شروع می‌شود: {e}")
                self.persons, self.next_id = [], 1

    def save(self):
        import json
        with self._lock:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"next_id": self.next_id, "persons": self.persons}, f, ensure_ascii=False)
            os.replace(tmp, self.path)

    def get(self, code: str):
        for p in self.persons:
            if p["code"] == code:
                return p
        return None

    def _nearest(self, emb, person):
        e = np.asarray(emb, dtype=np.float64)
        return min(float(np.linalg.norm(e - np.asarray(s, dtype=np.float64)))
                   for s in person.get("embeddings", []))

    def match(self, embedding, tolerance: float):
        with self._lock:
            best_person, best_dist = None, float("inf")
            second = float("inf")
            for p in self.persons:
                d = self._nearest(embedding, p)
                if d < best_dist:
                    second, best_dist, best_person = best_dist, d, p
                elif d < second:
                    second = d
            if best_person is not None and best_dist <= tolerance:
                return best_person, best_dist
            return None, best_dist

    def match_margin(self, embedding):
        """(بهترین نفر, فاصله, فاصله نفر دوم) — برای تشخیص ابهام بین دو نفر."""
        scored = sorted(((self._nearest(embedding, p), p) for p in self.persons), key=lambda x: x[0])
        if not scored:
            return None, float("inf"), float("inf")
        second = scored[1][0] if len(scored) > 1 else float("inf")
        return scored[0][1], float(scored[0][0]), float(second)

    def add_person(self, embedding) -> dict:
        with self._lock:
            code = f"P-{self.next_id:03d}"
            self.next_id += 1
            person = {
                "code": code,
                "first_seen": now_iso(),
                "last_seen": now_iso(),
                "visits": 1,
                "frames_seen": 0,
                "embeddings": [np.asarray(embedding, dtype=np.float64).tolist()],
            }
            self.persons.append(person)
            self.save()
            print(f"[جدید] نفر جدید شناسایی شد: {code}  (مجموع افراد: {len(self.persons)})")
            return person

    def maybe_add_exemplar(self, person: dict, embedding, min_dist=0.28, cap=20) -> bool:
        with self._lock:
            if len(person["embeddings"]) >= cap:
                return False
            if self._nearest(embedding, person) > min_dist:
                person["embeddings"].append(np.asarray(embedding, dtype=np.float64).tolist())
                return True
            return False

    def delete_person(self, code: str) -> bool:
        with self._lock:
            before = len(self.persons)
            self.persons = [p for p in self.persons if p["code"] != code]
            if len(self.persons) != before:
                self.save()
                return True
            return False

    def merge_persons(self, keep_code: str, drop_code: str) -> bool:
        with self._lock:
            keep, drop = self.get(keep_code), self.get(drop_code)
            if keep is None or drop is None:
                return False
            for emb in drop.get("embeddings", []):
                self.maybe_add_exemplar(keep, emb, min_dist=0.20)
            keep["visits"] = keep.get("visits", 1) + drop.get("visits", 1)
            keep["frames_seen"] = keep.get("frames_seen", 0) + drop.get("frames_seen", 0)
            if drop.get("first_seen", "") < keep.get("first_seen", "9"):
                keep["first_seen"] = drop["first_seen"]
            self.delete_person(drop_code)
            self.save()
            return True

    def list_persons(self):
        if not self.persons:
            print("هنوز هیچ فردی در دیتابیس نیست.")
            return
        print(f"{'کد':<10} {'اولین دیدار':<20} {'آخرین دیدار':<20} {'تعداد مراجعات':<14} {'بردار ذخیره‌شده'}")
        print("-" * 90)
        for p in sorted(self.persons, key=lambda x: x["code"]):
            print(f"{p['code']:<10} {p.get('first_seen','-'):<20} {p.get('last_seen','-'):<20} "
                  f"{p.get('visits',1):<14} {len(p.get('embeddings',[]))}")

    def reset(self):
        with self._lock:
            self.persons, self.next_id = [], 1
            if os.path.exists(self.path):
                os.remove(self.path)
            print("دیتابیس پاک شد. همه کدها از P-001 از نو شروع می‌شوند.")


# ----------------------------------------------------------------------------
# رسم دایره روی چهره
# ----------------------------------------------------------------------------
def _label_pill(frame, cx, top_y, label, color, fg=(20, 20, 20)):
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2
    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
    lx = max(4, min(int(cx - tw // 2), frame.shape[1] - tw - 16))
    ly = max(th + 14, int(top_y))
    cv2.rectangle(frame, (lx - 8, ly - th - 9), (lx + tw + 8, ly + 4), color, -1)
    cv2.putText(frame, label, (lx, ly), font, scale, fg, thick, cv2.LINE_AA)


def draw_face_circle(frame, box, label, color, dashed=False, activity=None):
    x1, y1, x2, y2 = [int(v) for v in box]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    radius = int(max(w, h) * 0.62)
    if dashed:
        for start in range(0, 360, 36):
            cv2.ellipse(frame, (cx, cy), (radius, radius), 0, start, start + 22, color, 2, cv2.LINE_AA)
    else:
        cv2.circle(frame, (cx, cy), radius, color, 3, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), radius + 7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 3, color, -1, cv2.LINE_AA)
    _label_pill(frame, cx, cy - radius - 10, label, color,
                fg=(255, 255, 255) if dashed else (20, 20, 20))
    if activity:
        act_colors = {"DRINKING": (90, 190, 255), "EYES CLOSED": (170, 170, 170),
                      "HAPPY": (80, 220, 130), "SAD": (255, 170, 80), "SURPRISED": (210, 130, 255),
                      "ANGRY": (90, 90, 255), "FEAR": (70, 160, 255), "DISGUST": (130, 210, 110)}
        act_color = next((c for k, c in act_colors.items() if activity.startswith(k)), (200, 140, 255))
        _label_pill(frame, cx, cy + radius + 26, activity, act_color, fg=(20, 20, 20))
    return frame


def draw_hud(frame, fps, n_known, n_confirmed, n_candidates):
    lines = [f"FPS: {fps:.1f}   Known: {n_known}   Faces: {n_confirmed}   Scanning: {n_candidates}",
             "Q = quit   S = screenshot"]
    y = 28
    for line in lines:
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (10, y - th - 8), (tw + 22, y + 6), (0, 0, 0), -1)
        cv2.putText(frame, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        y += 30
    return frame


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ----------------------------------------------------------------------------
# آشکارسازها: خروجی مشترک Detection
# ----------------------------------------------------------------------------
class Det:
    __slots__ = ("box", "emb", "landmarks", "lm_kind", "blendshapes")

    def __init__(self, box, emb=None, landmarks=None, lm_kind=None, blendshapes=None):
        self.box = np.asarray(box, dtype=np.float64)      # x1,y1,x2,y2 در مختصات فریم اصلی
        # emb فقط در صورت نیاز (کاندید/ابهام/نمونه‌گیری) با detector.encode پر می‌شود —
        # محاسبه‌ی آن در هر فریم علت اصلی تیکه‌تیکه شدن ویدیو بود.
        self.emb = None if emb is None else np.asarray(emb, dtype=np.float64)
        self.landmarks = landmarks                        # آرایه نقاط (پیکسلی، فریم اصلی) یا None
        self.lm_kind = lm_kind                            # 'mp' | 'dlib' | None
        self.blendshapes = blendshapes                    # دیکشنری ۵۲ امتیاز حالت چهره یا None


def _prepare_small(frame_bgr, proc_width):
    h, w = frame_bgr.shape[:2]
    scale = proc_width / w if w > proc_width else 1.0
    small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)),
                       interpolation=cv2.INTER_LINEAR) if scale < 1.0 else frame_bgr
    return small, scale


def dlib68_from_face_recognition_dict(shape: dict):
    """خروجی face_landmarks را به آرایه‌ی استاندارد ۶۸نقطه‌ای تبدیل کن."""
    tl, bl = shape["top_lip"], shape["bottom_lip"]
    outer = [tl[0], tl[1], tl[2], tl[3], tl[4], tl[5], tl[6],
             bl[1], bl[2], bl[3], bl[4], bl[5]]
    inner = [tl[11], tl[10], tl[9], tl[8], tl[7], bl[10], bl[9], bl[8]]
    pts = (list(shape["chin"]) + list(shape["left_eyebrow"]) + list(shape["right_eyebrow"])
           + list(shape["nose_bridge"]) + list(shape["nose_tip"])
           + list(shape["left_eye"]) + list(shape["right_eye"]) + outer + inner)
    return np.asarray(pts, dtype=np.float64)


def _encode_box(frame_bgr, box_full, proc_width):
    """محاسبه‌ی تنبل embedding برای یک جعبه — فقط وقتی موتور واقعاً لازمش دارد."""
    small, scale = _prepare_small(frame_bgr, proc_width)
    sh, sw = small.shape[:2]
    x1 = max(0.0, min(float(sw), float(box_full[0]) * scale))
    y1 = max(0.0, min(float(sh), float(box_full[1]) * scale))
    x2 = max(0.0, min(float(sw), float(box_full[2]) * scale))
    y2 = max(0.0, min(float(sh), float(box_full[3]) * scale))
    if x2 - x1 < 10 or y2 - y1 < 10:
        return None
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    _require_face_recognition()
    encs = face_recognition.face_encodings(rgb, [(int(y1), int(x2), int(y2), int(x1))])
    return encs[0] if encs else None


class HOGDetector:
    name = "hog"

    def detect(self, frame_bgr, proc_width, min_face_w):
        small, scale = _prepare_small(frame_bgr, proc_width)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        _require_face_recognition()
        locations = face_recognition.face_locations(rgb, model="hog")
        if not locations:
            return []
        try:
            shapes = face_recognition.face_landmarks(rgb, locations)
        except Exception:
            shapes = [None] * len(locations)
        out = []
        for (top, right, bottom, left), shape in zip(locations, shapes):
            if (right - left) / scale < min_face_w:
                continue
            box = [left / scale, top / scale, right / scale, bottom / scale]
            landmarks = None
            if shape is not None:
                try:
                    landmarks = dlib68_from_face_recognition_dict(shape) / scale
                except Exception:
                    landmarks = None
            out.append(Det(box, None, landmarks, "dlib" if landmarks is not None else None))
        return out

    def encode(self, frame_bgr, det: Det, proc_width):
        return _encode_box(frame_bgr, det.box, proc_width)

    def close(self):
        pass


class MediaPipeDetector:
    name = "mediapipe"

    def __init__(self, model_path=MP_MODEL):
        import mediapipe as mp
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"مدل MediaPipe پیدا نشد: {model_path}")
        self._mp = mp
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=5,
            output_face_blendshapes=True,      # برای تشخیص احساسات کل صورت (هزینه‌اش ناچیز است)
            min_face_detection_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr, proc_width, min_face_w):
        mp = self._mp
        small, scale = _prepare_small(frame_bgr, proc_width)
        sh, sw = small.shape[:2]
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        faces = result.face_landmarks or []
        if not faces:
            return []
        blend_all = result.face_blendshapes or []
        out = []
        for fi, fl in enumerate(faces):
            pts_small = np.array([[p.x * sw, p.y * sh] for p in fl], dtype=np.float64)
            x1, y1 = pts_small.min(axis=0); x2, y2 = pts_small.max(axis=0)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            bw, bh = (x2 - x1) * 1.18, (y2 - y1) * 1.12
            bx1 = max(0.0, cx - bw / 2); bx2 = min(float(sw), cx + bw / 2)
            by1 = max(0.0, cy - bh / 2); by2 = min(float(sh), cy + bh / 2)
            if (bx2 - bx1) / scale < min_face_w:
                continue
            blend = None
            if fi < len(blend_all):
                cats = getattr(blend_all[fi], "categories", blend_all[fi])
                blend = {}
                for cat in cats:
                    nm = getattr(cat, "category_name", None) or getattr(cat, "name", "")
                    if nm:
                        blend[nm] = float(getattr(cat, "score", 0.0))
            out.append(Det([bx1 / scale, by1 / scale, bx2 / scale, by2 / scale],
                           None, pts_small / scale, "mp", blend))
        return out

    def encode(self, frame_bgr, det: Det, proc_width):
        return _encode_box(frame_bgr, det.box, proc_width)

    def close(self):
        try:
            self._landmarker.close()
        except Exception:
            pass


def make_detector(name: str):
    if name == "mediapipe":
        try:
            return MediaPipeDetector()
        except Exception as e:
            print(f"[هشدار] MediaPipe در دسترس نیست ({e})؛fallback به HOG.")
            return HOGDetector()
    return HOGDetector()


# ----------------------------------------------------------------------------
# ترکینگ مقاوم + موتور شناسایی
# ----------------------------------------------------------------------------
class Track:
    _next = 1

    def __init__(self, det: Det, frame_idx: int):
        self.id = Track._next; Track._next += 1
        self.state = "candidate"          # candidate -> confirmed -> lost
        self.code = None
        self.box = det.box.copy()
        self.vel = np.zeros(4)            # سرعت هر مؤلفه (x1,y1,x2,y2) بر فریم
        self.emb_ema = det.emb.copy() if det.emb is not None else np.zeros(128)
        self.samples = [det.emb.copy()] if det.emb is not None else []
        self.last_emb_frame = frame_idx if det.emb is not None else -10 ** 9
        self.hits = 1
        self.created = frame_idx
        self.last_seen = frame_idx
        self.confirmed_at = None
        self.last_exemplar = frame_idx
        self._lost_event_sent = False
        self.last_det_emb = det.emb.copy() if det.emb is not None else None
        self.last_landmarks = det.landmarks
        self.last_lm_kind = det.lm_kind
        self.last_blendshapes = det.blendshapes
        self.last_det_frame = frame_idx

    def predict_box(self, frame_idx, max_horizon=18):
        dt = min(frame_idx - self.last_seen, max_horizon)
        return self.box + self.vel * dt

    def center(self, box=None):
        b = self.box if box is None else box
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    def update(self, det: Det, frame_idx: int):
        dt = max(1, frame_idx - self.last_seen)
        disp = det.box - self.box
        inst_vel = disp / dt
        speed = float(np.linalg.norm(inst_vel[:2]))
        if speed > 70:
            inst_vel = inst_vel * (70 / speed)
        self.vel = 0.55 * self.vel + 0.45 * inst_vel
        if iou(self.box, det.box) > 0.30 and speed < 25:
            self.box = 0.45 * self.box + 0.55 * det.box
        else:
            self.box = det.box.copy()
        if det.emb is not None:
            alpha = 0.35 if self.state == "candidate" else 0.22
            if np.linalg.norm(self.emb_ema) > 0:
                self.emb_ema = (1 - alpha) * self.emb_ema + alpha * det.emb
            else:
                self.emb_ema = det.emb.copy()
            if self.state == "candidate" and len(self.samples) < 14:
                self.samples.append(det.emb.copy())
            self.last_det_emb = det.emb.copy()
            self.last_emb_frame = frame_idx
        self.last_landmarks = det.landmarks
        self.last_lm_kind = det.lm_kind
        self.last_blendshapes = det.blendshapes
        self.last_det_frame = frame_idx
        self.last_seen = frame_idx
        self.hits += 1
        self._lost_event_sent = False


class TrackView:
    __slots__ = ("track_id", "code", "state", "box", "is_new", "hits")

    def __init__(self, t: Track, frame_idx):
        self.track_id, self.code, self.state = t.id, t.code, t.state
        self.box = t.predict_box(frame_idx) if frame_idx - t.last_seen <= 18 else t.box
        self.is_new = t.confirmed_at is not None and (frame_idx - t.confirmed_at) < 90
        self.hits = t.hits


class EngineResult:
    pass


class RecognitionEngine:
    def __init__(self, db: FaceDatabase, tolerance=0.55, proc_width=640, process_every=2,
                 min_face_w=55, detector_name="mediapipe",
                 confirm_hits=5, grace_frames=20, dormant_frames=240, candidate_lost_frames=90):
        _require_face_recognition()
        self.db = db
        self.tolerance = float(tolerance)
        self.proc_width = int(proc_width)
        self.process_every = max(1, int(process_every))
        self.min_face_w = int(min_face_w)
        self.detector = make_detector(detector_name)
        self.confirm_hits = int(confirm_hits)
        self.grace_frames = int(grace_frames)
        self.dormant_frames = int(dormant_frames)
        self.candidate_lost_frames = int(candidate_lost_frames)
        self.tracks: list[Track] = []
        self.frame_idx = 0
        self._det_round = 0
        self._last_det_frame = -10 ** 9
        self._dirty = False
        self._last_save_t = 0.0
        # تشخیص حالت چهره (احساس / چشم / نگاه / آب‌خوردن)
        self._states = {}          # track_id -> FaceStateTracker
        self._cur_states = {}
        self._last_hands = []
        self._last_hand_round = -10 ** 9
        try:
            self.hand_detector = HandDetector()
        except Exception as e:
            print(f"[هشدار] تشخیص دست در دسترس نیست ({e})؛ آب‌خوردن فقط از شیب سر حدس زده می‌شود.")
            self.hand_detector = None
        # حذف/ریست زنده از UI: کدها اینجا صف می‌شوند و در ابتدای فریم بعدی
        # (داخل نخ موتور) روی ترک‌ها اعمال می‌شوند — بدون race با پردازش.
        self._pending_invalidate = set()
        self._pending_invalidate_all = False

    def invalidate_code(self, code: str):
        """ترک‌های دارای این کد را به کاندید برگردان (بعد از حذف از دیتابیس). از هر نخی امن است."""
        self._pending_invalidate.add(code)

    def invalidate_all(self):
        self._pending_invalidate_all = True

    def _apply_pending(self):
        events = []
        if not self._pending_invalidate and not self._pending_invalidate_all:
            return events
        for tr in self.tracks:
            if tr.code is None:
                continue
            if self._pending_invalidate_all or tr.code in self._pending_invalidate:
                code = tr.code
                tr.code = None
                tr.state = "candidate"
                tr.samples = [tr.last_det_emb.copy()]
                tr.hits = 1
                tr.confirmed_at = None
                events.append({"type": "invalidated", "code": code, "track_id": tr.id})
        self._pending_invalidate.clear()
        self._pending_invalidate_all = False
        return events

    # --- ابزارها -----------------------------------------------------------
    def _motion_cost(self, tr: Track, det: Det):
        """هزینه‌ی تطبیق حرکتی (بدون embedding) — فاز سریع تطبیق."""
        pred = tr.predict_box(self.frame_idx)
        ov = iou(pred, det.box)
        tc, dc = tr.center(pred), tr.center(det.box)
        denom = max(10.0, max(tr.box[2] - tr.box[0], det.box[2] - det.box[0]))
        center_norm = float(np.linalg.norm(dc - tc)) / denom
        area_t = max(1.0, (tr.box[2] - tr.box[0]) * (tr.box[3] - tr.box[1]))
        area_d = max(1.0, (det.box[2] - det.box[0]) * (det.box[3] - det.box[1]))
        size_pen = min(1.0, abs(np.log(area_d / area_t)))
        allowed = (ov > 0.08) or (center_norm < 1.0)
        if not allowed:
            return 1e6
        return 0.60 * (1 - ov) + 0.28 * min(center_norm, 1.5) + 0.12 * size_pen

    # --- تأیید هویت کاندید -------------------------------------------------
    def _confirm(self, cand: Track, events: list):
        mean_emb = np.mean(cand.samples, axis=0) if cand.samples else cand.emb_ema
        # ۱) احیای ترک گمشدهٔ خودش (همان نفر که قاب را ترک کرده و برگشته)
        best_lost, best_d = None, float("inf")
        for tr in self.tracks:
            if tr is cand or tr.code is None:
                continue
            if not (tr.state == "lost" or (tr.state == "confirmed" and self.frame_idx - tr.last_seen >= 2)):
                continue
            d = float(np.linalg.norm(tr.emb_ema - mean_emb))
            if d < best_d:
                best_d, best_lost = d, tr
        if best_lost is not None and best_d <= self.tolerance:
            code = best_lost.code
            best_lost.box = cand.box.copy(); best_lost.vel = cand.vel.copy()
            best_lost.emb_ema = 0.6 * best_lost.emb_ema + 0.4 * mean_emb
            best_lost.last_seen = self.frame_idx
            best_lost.last_det_emb = cand.last_det_emb
            best_lost.last_emb_frame = cand.last_emb_frame
            best_lost.last_landmarks = cand.last_landmarks
            best_lost.last_lm_kind = cand.last_lm_kind
            best_lost.last_blendshapes = cand.last_blendshapes
            best_lost.last_det_frame = cand.last_det_frame
            best_lost.state = "confirmed"; best_lost._lost_event_sent = False
            best_lost.hits += cand.hits
            p = self.db.get(code)
            if p:
                p["last_seen"] = now_iso()
                if self.db.maybe_add_exemplar(p, mean_emb):
                    self._dirty = True
            self.tracks.remove(cand)
            events.append({"type": "recovered", "code": code, "track_id": best_lost.id})
            return

        # ۲) تطابق با دیتابیس
        person, dist = self.db.match(mean_emb, self.tolerance)
        if person is not None:
            code = person["code"]
            # انحصار: اگر ترک فعال دیگری همین کد را دارد، این کاندید تکراری است -> ادغام
            twin = next((t for t in self.tracks if t is not cand and t.code == code
                         and t.state == "confirmed" and self.frame_idx - t.last_seen <= self.grace_frames), None)
            if twin is not None:
                if self.db.maybe_add_exemplar(person, mean_emb):
                    self._dirty = True
                self.tracks.remove(cand)
                events.append({"type": "merged_duplicate", "code": code, "track_id": cand.id})
                return
            cand.code = code; cand.state = "confirmed"; cand.confirmed_at = self.frame_idx
            person["last_seen"] = now_iso()
            person["visits"] = person.get("visits", 1) + 1
            if self.db.maybe_add_exemplar(person, mean_emb):
                self._dirty = True
            events.append({"type": "recognized", "code": code, "dist": round(float(dist), 3), "track_id": cand.id})
            return

        # ۳) نفر واقعاً جدید
        person = self.db.add_person(mean_emb)
        cand.code = person["code"]; cand.state = "confirmed"; cand.confirmed_at = self.frame_idx
        events.append({"type": "new_person", "code": person["code"], "track_id": cand.id})

    # --- به‌روزرسانی ترک‌ها با دتکشن‌های جدید --------------------------------
    def _ensure_emb(self, det: Det, frame_bgr):
        if det.emb is None:
            det.emb = self.detector.encode(frame_bgr, det, self.proc_width)
        return det.emb

    def _update_tracks(self, dets, frame_bgr):
        events = []
        pool = self.tracks[:]
        matched_t, matched_d = {}, {}
        if pool and dets:
            # فاز ۱: تطبیق حرکتی سریع (بدون embedding)
            C = np.full((len(pool), len(dets)), 1e6)
            for i, tr in enumerate(pool):
                for j, det in enumerate(dets):
                    C[i, j] = self._motion_cost(tr, det)
            pairs = []
            if linear_sum_assignment is not None:
                rows, cols = linear_sum_assignment(C)
                pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if C[r, c] < 1e5]
            else:
                cand = sorted(((C[i, j], i, j) for i in range(len(pool)) for j in range(len(dets)) if C[i, j] < 1e5))
                used_t, used_d = set(), set()
                for _, i, j in cand:
                    if i not in used_t and j not in used_d:
                        used_t.add(i); used_d.add(j); pairs.append((i, j))
            tentative = {i: j for i, j in pairs if C[i, j] < 0.95}
            # فاز ۲: فقط برای مچ‌های دوپهلو embedding محاسبه و ابهام رفع می‌شود
            for i, j in list(tentative.items()):
                col = C[:, j]
                order = np.argsort(col)
                if len(order) > 1 and col[order[0]] < 1e5 and col[order[1]] - col[order[0]] < 0.08:
                    emb = self._ensure_emb(dets[j], frame_bgr)
                    i2 = int(order[1])
                    if (emb is not None and i2 != i and i2 not in tentative
                            and np.linalg.norm(pool[i].emb_ema) > 0 and np.linalg.norm(pool[i2].emb_ema) > 0):
                        d_best = float(np.linalg.norm(pool[i].emb_ema - emb))
                        d_second = float(np.linalg.norm(pool[i2].emb_ema - emb))
                        if d_second < d_best - 0.15 and d_second < 0.75:
                            del tentative[i]
                            tentative[i2] = j
            matched_t = tentative
            matched_d = {j: i for i, j in matched_t.items()}
            # embedding فقط برای کاندیدها و نمونه‌داری دوره‌ای ترک‌های تأییدشده
            for i, j in matched_t.items():
                tr = pool[i]
                if tr.state == "candidate" or self.frame_idx - tr.last_emb_frame >= 45:
                    self._ensure_emb(dets[j], frame_bgr)

        for i, j in matched_t.items():
            tr = pool[i]
            was_lost = tr.state == "lost"
            tr.update(dets[j], self.frame_idx)
            if was_lost and tr.code is not None:
                tr.state = "confirmed"
                events.append({"type": "recovered", "code": tr.code, "track_id": tr.id})
            elif was_lost:
                tr.state = "candidate"

        for j, det in enumerate(dets):
            if j not in matched_d:
                self._ensure_emb(det, frame_bgr)
                self.tracks.append(Track(det, self.frame_idx))

        # تأیید کاندیدها
        for tr in list(self.tracks):
            if tr.state == "candidate" and tr.hits >= self.confirm_hits \
                    and self.frame_idx - tr.last_seen <= self.grace_frames:
                self._confirm(tr, events)

        # نمونهٔ جدید از ترک‌های تأییدشده (نمای تازه یاد بگیر، ولی کد را عوض نکن)
        for tr in self.tracks:
            if tr.state == "confirmed" and tr.last_emb_frame == self.frame_idx \
                    and tr.last_det_emb is not None \
                    and self.frame_idx - tr.last_exemplar >= 45:
                p = self.db.get(tr.code)
                if p and self.db.maybe_add_exemplar(p, tr.last_det_emb):
                    self._dirty = True
                    tr.last_exemplar = self.frame_idx

        # انقضای ترک‌ها
        for tr in list(self.tracks):
            age = self.frame_idx - tr.last_seen
            limit = self.dormant_frames if tr.state != "candidate" else self.candidate_lost_frames
            if tr.state != "lost" and age > self.grace_frames:
                tr.state = "lost"
                if not tr._lost_event_sent:
                    tr._lost_event_sent = True
                    events.append({"type": "lost", "code": tr.code, "track_id": tr.id})
            if age > limit:
                self.tracks.remove(tr)
                self._states.pop(tr.id, None)
                events.append({"type": "expired", "code": tr.code, "track_id": tr.id})
        return events

    def _update_states(self, frame_bgr):
        """تشخیص حالت چهره (احساس/چشم/نگاه/آب‌خوردن) برای ترک‌های تازه‌به‌روزشده."""
        events, states = [], {}
        now = time.monotonic()
        visible = [t for t in self.tracks
                   if t.state in ("confirmed", "candidate")
                   and t.last_det_frame == self._last_det_frame
                   and (t.last_landmarks is not None or t.last_blendshapes)]
        if not visible:
            return events, states
        # تشخیص دست هر ۴ راند یک‌بار (هزینه‌اش بین راندها پخش می‌شود تا ویدیو روان بماند)
        if self.hand_detector is not None and self._det_round - self._last_hand_round >= 4:
            try:
                self._last_hands = self.hand_detector.detect(frame_bgr, self.proc_width)
            except Exception:
                self._last_hands = []
            self._last_hand_round = self._det_round
        hand_avail = self.hand_detector is not None
        for tr in visible:
            feat = mouth_features(tr.last_landmarks, tr.last_lm_kind, tr.box) if tr.last_landmarks is not None else None
            tracker = self._states.get(tr.id)
            if tracker is None:
                tracker = FaceStateTracker(hand_avail)
                self._states[tr.id] = tracker
            near = False
            if feat is not None and self._last_hands:
                near, _ = hand_near_mouth(self._last_hands, feat["mouth_box"], feat["face_w"])
            for ev in tracker.update(now, tr.last_landmarks, tr.last_lm_kind, tr.box, tr.last_blendshapes, near):
                ev2 = dict(ev)
                ev2["code"], ev2["track_id"] = tr.code, tr.id
                events.append(ev2)
            info = tracker.state_info
            info["code"] = tr.code
            states[tr.id] = info
        return events, states

    # --- پردازش فریم ---------------------------------------------------------
    def process(self, frame_bgr, annotate=True):
        self.frame_idx += 1
        events = self._apply_pending()
        detection_ran = False
        recent_visible = any(t.state in ("confirmed", "candidate")
                             and self.frame_idx - t.last_seen <= self.grace_frames for t in self.tracks)
        if (self.frame_idx - 1) % self.process_every == 0 or not recent_visible:
            dets = self.detector.detect(frame_bgr, self.proc_width, self.min_face_w)
            self._last_det_frame = self.frame_idx
            self._det_round += 1
            detection_ran = True
            events = events + self._update_tracks(dets, frame_bgr)
            state_events, self._cur_states = self._update_states(frame_bgr)
            events = events + state_events
            if self._dirty and time.monotonic() - self._last_save_t > 2.0:
                self.db.save(); self._dirty = False; self._last_save_t = time.monotonic()
        views = [TrackView(t, self.frame_idx) for t in self.tracks
                 if t.state in ("confirmed", "candidate") and self.frame_idx - t.last_seen <= self.grace_frames]

        result = EngineResult()
        result.tracks = views
        result.events = events
        result.states = self._cur_states
        result.detection_ran = detection_ran
        result.frame_idx = self.frame_idx
        result.n_known = len(self.db.persons)
        result.n_confirmed = sum(1 for v in views if v.state == "confirmed")
        result.n_candidates = sum(1 for v in views if v.state == "candidate")

        if annotate:
            for v in views:
                if v.state == "candidate":
                    draw_face_circle(frame_bgr, v.box, f"#{v.track_id} scanning", CANDIDATE_BGR, dashed=True)
                else:
                    st = self._cur_states.get(v.track_id)
                    act_label = None
                    if st:
                        if st.get("drinking"):
                            act_label = "DRINKING" + ("?" if st["drinking"] == "low" else "")
                        elif st.get("eyes_closed"):
                            act_label = "EYES CLOSED"
                        elif st.get("emotion") not in (None, "NEUTRAL"):
                            act_label = st["emotion"]
                    color = color_for_code(v.code)
                    label = f"{v.code}  [NEW]" if v.is_new else v.code
                    draw_face_circle(frame_bgr, v.box, label, color, activity=act_label)
            result.frame = frame_bgr
        else:
            result.frame = frame_bgr
        return result

    def process_image(self, frame_bgr):
        """پردازش تک‌عکس: بدون انتظار برای تأیید چندفریمی، match-or-create فوری."""
        dets = self.detector.detect(frame_bgr, self.proc_width, self.min_face_w)
        assigned = []
        state_info = None
        for det in dets:
            self._ensure_emb(det, frame_bgr)
            if det.emb is None:
                continue
            person, dist = self.db.match(det.emb, self.tolerance)
            is_new = person is None
            if is_new:
                person = self.db.add_person(det.emb)
            else:
                self.db.maybe_add_exemplar(person, det.emb)
                person["last_seen"] = now_iso()
            assigned.append((det, person["code"], is_new, dist))
            draw_face_circle(frame_bgr, det.box, f"{person['code']}  [NEW]" if is_new else person["code"],
                             color_for_code(person["code"]))
            if state_info is None and det.blendshapes:
                try:
                    scores = blendshape_emotion_scores(det.blendshapes)
                    top = max(scores, key=lambda e: scores[e])
                    thr = EMOTION_THRESHOLDS.get(top, 2.0)
                    emo = top if scores[top] >= thr else "NEUTRAL"
                    state_info = {"emotion": emo, "score": round(float(scores[top]), 3),
                                  "top_emotion": top, "code": person["code"]}
                    if emo != "NEUTRAL":
                        draw_face_circle(frame_bgr, det.box, emo, color_for_code(person["code"]), activity=emo)
                except Exception:
                    state_info = None
        self.db.save()
        return assigned, state_info

    def close(self):
        if self._dirty:
            self.db.save(); self._dirty = False
        def _close_native():
            try:
                self.detector.close()
            except Exception:
                pass
            if self.hand_detector is not None:
                try:
                    self.hand_detector.close()
                except Exception:
                    pass
        # بستن گراف‌های MediaPipe معمولاً سریع است، اما watchdog می‌گذاریم تا
        # یک هنگ نِیتیو احتمالی، توقف برنامه را برای همیشه قفل نکند.
        th = threading.Thread(target=_close_native, daemon=True)
        th.start()
        th.join(timeout=3.0)
        if th.is_alive():
            print("[هشدار] بستن مدل‌ها طول کشید؛ بدون انتظار ادامه می‌دهیم.")


# ----------------------------------------------------------------------------
# حالت کنسولی (CLI) — مثل قبل ولی با موتور جدید
# ----------------------------------------------------------------------------
def run_live_cli(source, engine: RecognitionEngine, output_path=None, is_video_file=False):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"خطا: منبع ویدیو باز نشد: {source}")
        return 1
    writer = None
    if output_path:
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))
    show_window = not (output_path and not isinstance(source, int))
    is_camera = isinstance(source, int)
    if is_camera:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # فقط تازه‌ترین فریم — بدون انباشت تأخیر و پرش

    fps_ema, last_t = 0.0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.time(); dt = now - last_t; last_t = now
            if dt > 0:
                fps_ema = fps_ema * 0.9 + min(1.0 / dt, 120.0) * 0.1
            result = engine.process(frame, annotate=True)
            for ev in result.events:
                extra = ""
                if ev["type"] == "emotion":
                    extra = f" emotion={ev.get('emotion','')} score={ev.get('score','')}"
                elif ev["type"] == "eyes_closed_end":
                    extra = f" duration={ev.get('duration','')}s"
                elif ev["type"] in ("drink_start", "drink_end"):
                    extra = f" confidence={ev.get('confidence','')}" + (f" duration={ev['duration']}s" if "duration" in ev else "")
                print(f"[{ev['type']}] {ev.get('code') or ''} track#{ev.get('track_id','')}{extra}")
            if is_camera:
                for _ in range(5):            # فریم‌های صف‌مانده را دور بریز تا تازه بمانیم
                    if not cap.grab():
                        break

            draw_hud(frame, fps_ema, result.n_known, result.n_confirmed, result.n_candidates)
            if writer is not None:
                writer.write(frame)
            if show_window:
                cv2.imshow("Face Recognition", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("s"), ord("S")):
                    os.makedirs(os.path.join(BASE_DIR, "output"), exist_ok=True)
                    name = os.path.join(BASE_DIR, "output", f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png")
                    cv2.imwrite(name, frame)
                    print(f"[اسکرین‌شات] {name}")
    except KeyboardInterrupt:
        print("\nتوقف توسط کاربر.")
    finally:
        engine.close()
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print(f"تمام شد. افراد شناخته‌شده: {len(engine.db.persons)} | دیتابیس: {engine.db.path}")
    return 0


def run_image_cli(path, engine: RecognitionEngine, output_path=None):
    frame = cv2.imread(path)
    if frame is None:
        print(f"خطا: عکس خوانده نشد: {path}")
        return 1
    assigned, state_info = engine.process_image(frame)
    if not assigned:
        print("چهره‌ای در عکس پیدا نشد.")
    for det, code, is_new, dist in assigned:
        dist_s = f"{dist:.3f}" if dist == dist and abs(dist) != float("inf") else "-"
        print(f"{code}{' (جدید)' if is_new else ''}  box={[int(v) for v in det.box]} dist={dist_s}")
    if state_info:
        print(f"[حالت چهره] {state_info['emotion']} (امتیاز {state_info['score']:.2f}) code={state_info.get('code')}")
    out = output_path or os.path.join(BASE_DIR, "output", "annotated_" + os.path.basename(path))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    cv2.imwrite(out, frame)
    print(f"خروجی ذخیره شد: {out}")
    engine.close()
    return 0


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="سیستم تشخیص چهره — نسخه ۳ (روان + حالت‌های چهره)")
    ap.add_argument("--camera", type=int, default=0, help="شماره وبکم (پیش‌فرض 0)")
    ap.add_argument("--image", type=str, default=None, help="مسیر یک عکس برای پردازش تکی")
    ap.add_argument("--video", type=str, default=None, help="مسیر فایل ویدیو")
    ap.add_argument("--output", type=str, default=None, help="مسیر خروجی عکس/ویدیوی حاشیه‌نویسی‌شده")
    ap.add_argument("--db", type=str, default=DEFAULT_DB, help="مسیر فایل دیتابیس")
    ap.add_argument("--tolerance", type=float, default=0.55, help="آستانه تطابق (پیش‌فرض 0.55)")
    ap.add_argument("--width", type=int, default=640, help="عرض پردازش فریم (پیش‌فرض 640)")
    ap.add_argument("--process-every", type=int, default=2, help="تشخیص هر چند فریم یک‌بار (پیش‌فرض 2)")
    ap.add_argument("--min-face", type=int, default=55, help="حداقل عرض چهره به پیکسل")
    ap.add_argument("--detector", choices=["mediapipe", "hog"], default="mediapipe",
                    help="آشکارساز چهره (پیش‌فرض mediapipe — مقاوم به زاویه و حرکت)")
    ap.add_argument("--confirm-hits", type=int, default=5,
                    help="تعداد فریم تأیید قبل از ساخت/اختصاص کد (پیش‌فرض 5)")
    ap.add_argument("--ui", action="store_true", help="رابط گرافیکی (پیش‌فرض در اجرای وبکم)")
    ap.add_argument("--cli", action="store_true", help="حالت کنسولی با پنجره OpenCV")
    ap.add_argument("--list", action="store_true", help="فقط لیست افراد شناخته‌شده را نشان بده")
    ap.add_argument("--reset-db", action="store_true", help="پاک کردن کل دیتابیس و شروع از صفر")
    ap.add_argument("--delete", type=str, default=None, metavar="CODE",
                    help="حذف یک نفر از دیتابیس، مثلاً: --delete P-003")
    ap.add_argument("--merge", type=str, nargs=2, default=None, metavar=("KEEP", "DROP"),
                    help="ادغام DROP در KEEP و حذف DROP، مثلاً: --merge P-001 P-003")
    ap.add_argument("--export-db", type=str, default=None, metavar="PATH",
                    help="کپی گرفتن از فایل دیتابیس در مسیر داده‌شده")
    args = ap.parse_args()

    db = FaceDatabase(args.db)
    if args.reset_db:
        db.reset(); return 0
    if args.list:
        db.list_persons(); return 0
    if args.delete:
        if db.delete_person(args.delete):
            print(f"حذف شد: {args.delete}  (افراد باقی‌مانده: {len(db.persons)})")
        else:
            print(f"چنین کدی در دیتابیس نیست: {args.delete}")
            db.list_persons()
        return 0
    if args.merge:
        keep, drop = args.merge
        if db.merge_persons(keep, drop):
            print(f"ادغام شد: {drop} داخل {keep}  (افراد باقی‌مانده: {len(db.persons)})")
        else:
            print(f"ادغام ناموفق بود (کدها: {keep} , {drop}) — با --list کدها را چک کن.")
        return 0
    if args.export_db:
        import shutil
        db.save()
        os.makedirs(os.path.dirname(os.path.abspath(args.export_db)), exist_ok=True)
        shutil.copyfile(db.path, args.export_db)
        print(f"خروجی دیتابیس ذخیره شد: {args.export_db} ({len(db.persons)} نفر)")
        return 0

    print(f"افراد شناخته‌شده تا حالا: {len(db.persons)} | دیتابیس: {args.db}")

    if args.image:
        engine = RecognitionEngine(db, args.tolerance, args.width, args.process_every,
                                   args.min_face, args.detector, args.confirm_hits)
        return run_image_cli(args.image, engine, args.output)
    if args.video:
        engine = RecognitionEngine(db, args.tolerance, args.width, args.process_every,
                                   args.min_face, args.detector, args.confirm_hits)
        return run_live_cli(args.video, engine, output_path=args.output, is_video_file=True)

    use_ui = args.ui or not args.cli
    if use_ui:
        try:
            import ui_app
            return ui_app.run_ui(db, tolerance=args.tolerance, proc_width=args.width,
                                 process_every=args.process_every, min_face_w=args.min_face,
                                 detector_name=args.detector,
                                 camera=args.camera, confirm_hits=args.confirm_hits)
        except Exception as e:
            print(f"[هشدار] رابط گرافیکی اجرا نشد ({e})؛ حالت کنسولی:")
    print("وبکم شروع شد... برای خروج کلید Q را بزن.")
    engine = RecognitionEngine(db, args.tolerance, args.width, args.process_every,
                               args.min_face, args.detector, args.confirm_hits)
    return run_live_cli(args.camera, engine)


if __name__ == "__main__":
    sys.exit(main())
