#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
تشخیص حالت‌های چهره و فعالیت — نسخه ۳
----------------------------------------
تحلیل روی **کل صورت** انجام می‌شود (نه فقط دهان):
  • احساسات: شادی، غم، تعجب، عصبانیت، ترس، بیزاری، خنثی
    — از blendshapeهای آموزش‌دیده‌ی MediaPipe (ابرو، چشم، گونه، دهان، فک)
      و در حالت fallback (آشکارساز HOG) از هندسه‌ی کل لندمارک‌های ۶۸نقطه‌ای.
  • چشم بسته: از eyeBlink، جهت نگاه: از eyeLook* (یا هندسه‌ی سر در fallback).
  • آب‌خوردن/خوردن با دست: دست نزدیک دهان (HandLandmarker) و/یا خم‌شدن سر به عقب.

تصمیم نهایی هر حالت با هموارسازی زمانی + تأیید پایداری (~۰٫۶ ثانیه) گرفته می‌شود
تا نوسان فریم‌به‌فریم برچسب را نپراند. خنثی پیش‌فرض است و احساس باید از آستانه رد شود.
"""

import os
from collections import deque

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL = os.path.join(BASE_DIR, "models", "hand_landmarker.task")

MP_IDX = {"corner_l": 61, "corner_r": 291, "inner_top": 13, "inner_bottom": 14,
          "outer_top": 0, "outer_bottom": 17, "forehead": 10, "nose": 1, "chin": 152}
DLIB_IDX = {"corner_l": 48, "corner_r": 54, "inner_top": 62, "inner_bottom": 66,
            "outer_top": 51, "outer_bottom": 57, "forehead": 27, "nose": 33, "chin": 8}

EMOTIONS = ["HAPPY", "SAD", "SURPRISED", "ANGRY", "FEAR", "DISGUST", "NEUTRAL"]
# حداقل امتیاز هموارشده برای اینکه یک احساس «غالب» شود (محافظه‌کارانه: خنثی پیش‌فرض است)
EMOTION_THRESHOLDS = {
    "HAPPY": 0.40, "SAD": 0.38, "SURPRISED": 0.42,
    "ANGRY": 0.55, "FEAR": 0.45, "DISGUST": 0.40,
}


def _d(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def _clamp01(x):
    return float(min(1.0, max(0.0, x)))


def mouth_features(landmarks, kind, face_box):
    """ویژگی‌های هندسی دهان و شیب سر (برای تشخیص آب‌خوردن)."""
    lm = np.asarray(landmarks, dtype=np.float64)
    idx = MP_IDX if kind == "mp" else DLIB_IDX
    need = 478 if kind == "mp" else 68
    if len(lm) < need:
        return None
    face_w = max(1.0, float(face_box[2] - face_box[0]))
    corner_w = max(_d(lm[idx["corner_l"]], lm[idx["corner_r"]]), 1e-6)
    inner_h = _d(lm[idx["inner_top"]], lm[idx["inner_bottom"]])
    outer_h = _d(lm[idx["outer_top"]], lm[idx["outer_bottom"]])
    fore_nose = _d(lm[idx["forehead"]], lm[idx["nose"]])
    nose_chin = max(_d(lm[idx["nose"]], lm[idx["chin"]]), 1e-6)
    mouth_pts = lm[[idx[k] for k in ("corner_l", "corner_r", "inner_top", "inner_bottom", "outer_top", "outer_bottom")]]
    mouth_box = [float(mouth_pts[:, 0].min()), float(mouth_pts[:, 1].min()),
                 float(mouth_pts[:, 0].max()), float(mouth_pts[:, 1].max())]
    return {
        "inner_ratio": inner_h / face_w,
        "outer_ratio": outer_h / face_w,
        "mar": inner_h / corner_w,
        "pitch_ratio": fore_nose / nose_chin,
        "mouth_box": mouth_box,
        "face_w": face_w,
    }


# ----------------------------------------------------------------------------
# احساسات از blendshapeهای MediaPipe (کل صورت: ابرو + چشم + گونه + دهان + فک)
# ----------------------------------------------------------------------------
def _avg(blend, *names):
    vals = [blend.get(n, 0.0) for n in names]
    return float(np.mean(vals)) if vals else 0.0


def blendshape_emotion_scores(blend: dict) -> dict:
    smile = _avg(blend, "mouthSmileLeft", "mouthSmileRight")
    cheek_sq = _avg(blend, "cheekSquintLeft", "cheekSquintRight")
    dimple = _avg(blend, "mouthDimpleLeft", "mouthDimpleRight")
    brow_inner = blend.get("browInnerUp", 0.0)
    brow_outer = _avg(blend, "browOuterUpLeft", "browOuterUpRight")
    brow_down = _avg(blend, "browDownLeft", "browDownRight")
    eye_wide = _avg(blend, "eyeWideLeft", "eyeWideRight")
    eye_sq = _avg(blend, "eyeSquintLeft", "eyeSquintRight")
    frown = _avg(blend, "mouthFrownLeft", "mouthFrownRight")
    press = _avg(blend, "mouthPressLeft", "mouthPressRight")
    stretch = _avg(blend, "mouthStretchLeft", "mouthStretchRight")
    sneer = _avg(blend, "noseSneerLeft", "noseSneerRight")
    upper_up = _avg(blend, "mouthUpperUpLeft", "mouthUpperUpRight")
    jaw_open = blend.get("jawOpen", 0.0)

    return {
        "HAPPY": _clamp01(0.65 * smile + 0.25 * cheek_sq + 0.10 * dimple),
        "SAD": _clamp01(0.45 * brow_inner + 0.35 * frown + 0.20 * brow_outer),
        "SURPRISED": _clamp01(0.35 * brow_outer + 0.35 * eye_wide + 0.30 * jaw_open),
        "ANGRY": _clamp01(0.40 * brow_down + 0.30 * eye_sq + 0.30 * press),
        "FEAR": _clamp01(0.30 * brow_inner + 0.25 * brow_outer + 0.30 * eye_wide + 0.15 * stretch),
        "DISGUST": _clamp01(0.55 * sneer + 0.25 * brow_down + 0.20 * upper_up),
        "NEUTRAL": _clamp01(blend.get("_neutral", 0.0)),
    }


def gaze_scores(blend: dict) -> dict:
    """امتیاز خام هر جهت نگاه (نسبت به صفحه) از eyeLook*."""
    if not blend:
        return {}
    return {
        "Looking up": _avg(blend, "eyeLookUpLeft", "eyeLookUpRight"),
        "Looking down": _avg(blend, "eyeLookDownLeft", "eyeLookDownRight"),
        # نگاه به چپِ صفحه = چشم راستِ سوژه به بیرون + چشم چپ به داخل (و برعکس)
        "Looking left": _avg(blend, "eyeLookOutRight", "eyeLookInLeft"),
        "Looking right": _avg(blend, "eyeLookOutLeft", "eyeLookInRight"),
    }


def gaze_from_blendshapes(blend: dict):
    """جهت نگاه (نسبت به صفحه) از eyeLook* — خروجی برچسب یا None."""
    cand = gaze_scores(blend)
    if not cand:
        return None
    label, val = max(cand.items(), key=lambda kv: kv[1])
    return label if val > 0.45 else None


# ----------------------------------------------------------------------------
# احساسات از هندسه‌ی لندمارک ۶۸نقطه‌ای (fallback برای آشکارساز HOG)
# ----------------------------------------------------------------------------
def geometry_emotion_scores(landmarks68, face_box):
    lm = np.asarray(landmarks68, dtype=np.float64)
    if len(lm) < 68:
        return {e: 0.0 for e in EMOTIONS}, 0.0, None
    face_w = max(1.0, float(face_box[2] - face_box[0]))
    eye_l_c = lm[36:42].mean(axis=0); eye_r_c = lm[42:48].mean(axis=0)
    brow_raise = min(_d(lm[19], eye_l_c), _d(lm[24], eye_r_c)) / face_w

    def ear(a, b, c, d, e, f):
        return (_d(lm[a], lm[d]) + _d(lm[b], lm[e])) / max(2 * _d(lm[c], lm[f]), 1e-6)
    eye_open = 0.5 * (ear(37, 38, 36, 41, 40, 39) + ear(43, 44, 42, 47, 46, 45))
    mouth_w = max(_d(lm[48], lm[54]), 1e-6)
    smile = ((lm[51][1] + lm[57][1]) / 2 - (lm[48][1] + lm[54][1]) / 2) / mouth_w
    jaw_drop = _d(lm[57], lm[8]) / face_w

    scores = {
        "HAPPY": _clamp01(smile * 2.8),
        "SAD": _clamp01(max(0.0, -smile) * 2.2 + max(0.0, brow_raise - 0.11) * 2.0),
        "SURPRISED": _clamp01(max(0.0, brow_raise - 0.13) * 2.5 + max(0.0, jaw_drop - 0.20) * 1.8
                              + max(0.0, eye_open - 0.30) * 1.2),
        "ANGRY": _clamp01(max(0.0, 0.10 - brow_raise) * 2.5 + max(0.0, 0.20 - eye_open) * 1.8),
        "FEAR": _clamp01(max(0.0, brow_raise - 0.13) * 1.5 + max(0.0, eye_open - 0.32) * 1.5),
        "DISGUST": _clamp01(max(0.0, 0.10 - brow_raise) * 2.0 + max(0.0, 0.20 - eye_open) * 1.2),
        "NEUTRAL": 0.3,
    }
    blink_est = 0.9 if eye_open < 0.08 else 0.1
    # جهت نگاه تقریبی از جابه‌جایی بینی نسبت به مرکز چشم‌ها (چرخش سر)
    eye_mid_x = (eye_l_c[0] + eye_r_c[0]) / 2
    eye_dist = max(_d(eye_l_c, eye_r_c), 1e-6)
    offset = (lm[33][0] - eye_mid_x) / eye_dist
    gaze = "Looking right" if offset > 0.20 else ("Looking left" if offset < -0.20 else None)
    return scores, blink_est, gaze


# ----------------------------------------------------------------------------
class EmotionTracker:
    """هموارسازی زمانی + تأیید پایداری احساس غالب و چشم‌بسته."""

    def __init__(self, confirm_s=0.6):
        self.confirm_s = confirm_s
        self.ema = {e: 0.0 for e in EMOTIONS}
        self.confirmed = "NEUTRAL"
        self.candidate = "NEUTRAL"
        self.cand_since = 0.0
        self.eyes_closed = False
        self._eyes_since = None
        self._eyes_open_since = None

    def update(self, t: float, scores: dict, blink=None):
        events = []
        for e in EMOTIONS:
            v = scores.get(e, 0.0)
            self.ema[e] = 0.65 * self.ema[e] + 0.35 * float(v)
        label = max(EMOTIONS, key=lambda e: self.ema[e])
        if label in EMOTION_THRESHOLDS and self.ema[label] >= EMOTION_THRESHOLDS[label]:
            cand = label
        else:
            cand = "NEUTRAL"
        if cand != self.candidate:
            self.candidate, self.cand_since = cand, t
        elif cand != self.confirmed and t - self.cand_since >= self.confirm_s:
            self.confirmed = cand
            events.append({"type": "emotion", "emotion": cand,
                           "score": round(float(self.ema.get(cand, 0.0)), 3)})

        if blink is not None:
            if not self.eyes_closed:
                if blink > 0.6:
                    if self._eyes_since is None:
                        self._eyes_since = t
                    elif t - self._eyes_since >= 0.8:
                        self.eyes_closed = True
                        self._eyes_open_since = None
                        events.append({"type": "eyes_closed_start"})
                else:
                    self._eyes_since = None
            else:
                if blink < 0.35:
                    if self._eyes_open_since is None:
                        self._eyes_open_since = t
                    elif t - self._eyes_open_since >= 0.25:
                        dur = float(t - self._eyes_since) if self._eyes_since is not None else 0.0
                        self.eyes_closed = False
                        self._eyes_since = None
                        events.append({"type": "eyes_closed_end", "duration": round(dur, 2)})
                else:
                    self._eyes_open_since = None
        return events

    @property
    def top_score(self):
        label = max(EMOTIONS, key=lambda e: self.ema[e])
        return label, float(self.ema[label])


# ----------------------------------------------------------------------------
class DrinkDetector:
    CONFIRM_S = 0.5
    END_S = 0.6

    def __init__(self):
        self.state = "idle"            # idle -> candidate -> active
        self.cond_since = None
        self.active_start = None
        self._off_since = None
        self._tilt_since = None
        self._hand_since = None
        self._pitch_hist = deque(maxlen=300)
        self.confidence = "low"

    @property
    def active(self):
        return self.state == "active"

    def _baseline_pitch(self):
        if len(self._pitch_hist) < 15:
            return None
        return float(np.median([r for _, r in self._pitch_hist]))

    def update(self, t: float, feat: dict, hand_near: bool, hand_available: bool):
        events = []
        pitch = feat["pitch_ratio"]
        if self.state == "idle":
            self._pitch_hist.append((t, pitch))
        baseline = self._baseline_pitch()
        tilt_back = baseline is not None and pitch < baseline * 0.80
        mouth_open = feat["outer_ratio"] >= 0.04
        # پایداری جداگانه‌ی شیب سر و دست: تکیه‌دادن چانه روی دست (دست ثابت، سر صاف،
        # دهان بسته) نباید آب‌خوردن شود؛ برای همین دستِ تنها حداقل ۱ ثانیه پایدار
        # و دهان باز لازم دارد و شیب سر هم ۰٫۵ ثانیه پایدار.
        self._tilt_since = t if (tilt_back and self._tilt_since is None) else (None if not tilt_back else self._tilt_since)
        self._hand_since = t if (hand_near and self._hand_since is None) else (None if not hand_near else self._hand_since)
        tilt_ok = self._tilt_since is not None and t - self._tilt_since >= 0.5
        hand_ok = (self._hand_since is not None and t - self._hand_since >= 1.0
                   and hand_available and mouth_open)
        cond = (tilt_ok and (hand_near or mouth_open)) or hand_ok

        if self.state == "idle":
            if cond:
                self.state, self.cond_since = "candidate", t
                self.confidence = "high" if hand_available else "low"
        elif self.state == "candidate":
            if not cond:
                self.state, self.cond_since = "idle", None
            elif t - self.cond_since >= self.CONFIRM_S:
                self.state, self.active_start = "active", self.cond_since
                events.append({"type": "drink_start", "confidence": self.confidence})
        elif self.state == "active":
            if cond:
                self._off_since = None
                if hand_available:
                    self.confidence = "high"
            else:
                if self._off_since is None:
                    self._off_since = t
                elif t - self._off_since >= self.END_S:
                    events.append({"type": "drink_end", "duration": round(float(t - self.active_start), 2),
                                   "confidence": self.confidence})
                    self.state, self.cond_since, self.active_start, self._off_since = "idle", None, None, None
                    self.confidence = "low"
        return events


def hand_near_mouth(hands_px, mouth_box, face_w: float):
    """آیا دستی نزدیک دهان است؟ hands_px: لیست آرایه‌های (21,2). خروجی (نزدیک؟, کمترین فاصله)."""
    if not hands_px:
        return False, float("inf")
    x1, y1, x2, y2 = mouth_box
    mw, mh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    # محدوده‌ی نسبتاً تنگ دور دهان: دستِ زیر چانه (تکیه‌گاه) بیرون می‌ماند،
    # دستی که لیوان/غذا را جلوی دهان گرفته داخل می‌ماند.
    ex1, ey1, ex2, ey2 = x1 - 0.35 * mw, y1 - 0.5 * mh, x2 + 0.35 * mw, y2 + 0.7 * mh
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    best = float("inf")
    for hand in hands_px:
        pts = np.asarray(hand, dtype=np.float64)
        palm = pts[[0, 5, 9, 13, 17]].mean(axis=0)
        if ex1 <= palm[0] <= ex2 and ey1 <= palm[1] <= ey2:
            return True, 0.0
        for p in np.vstack([palm, pts[[4, 8, 12, 16, 20]]]):
            best = min(best, float(np.linalg.norm(p - np.array([cx, cy]))))
    return best < 0.22 * max(1.0, face_w), best


# ----------------------------------------------------------------------------
class HandDetector:
    """MediaPipe HandLandmarker — در صورت نبود مدل، موتور بدون آن ادامه می‌دهد."""

    def __init__(self, model_path=HAND_MODEL):
        import mediapipe as mp
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"مدل دست پیدا نشد: {model_path}")
        self._mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_bgr, proc_width: int):
        mp = self._mp
        import cv2
        h, w = frame_bgr.shape[:2]
        scale = proc_width / w if w > proc_width else 1.0
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else frame_bgr
        sh, sw = small.shape[:2]
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        hands = []
        for hand in (result.hand_landmarks or []):
            pts = np.array([[p.x * sw, p.y * sh] for p in hand], dtype=np.float64) / scale
            hands.append(pts)
        return hands

    def close(self):
        try:
            self._landmarker.close()
        except Exception:
            pass


class FaceStateTracker:
    """یک نمونه برای هر ترکِ نفر: احساس غالب + چشم بسته + جهت نگاه + آب‌خوردن."""

    def __init__(self, hand_available: bool):
        self.emotion = EmotionTracker()
        self.drink = DrinkDetector()
        self.hand_available = hand_available
        self.gaze = None
        self._gaze_ema = {}

    def update(self, t: float, landmarks, kind, face_box, blend, hand_near: bool):
        events = []
        feat = mouth_features(landmarks, kind, face_box) if landmarks is not None else None
        if feat is not None:
            events += self.drink.update(t, feat, hand_near, self.hand_available)
        if blend:
            scores = blendshape_emotion_scores(blend)
            blink = _avg(blend, "eyeBlinkLeft", "eyeBlinkRight")
            # هموارسازی + هیسترزیس جهت نگاه تا برچسب بین فریم‌ها نپرد
            for k, v in gaze_scores(blend).items():
                self._gaze_ema[k] = 0.7 * self._gaze_ema.get(k, 0.0) + 0.3 * float(v)
            if self._gaze_ema:
                glabel, gval = max(self._gaze_ema.items(), key=lambda kv: kv[1])
                if self.gaze is None:
                    if gval > 0.55:
                        self.gaze = glabel
                elif glabel == self.gaze:
                    if gval < 0.40:
                        self.gaze = None
                else:
                    cur_val = self._gaze_ema.get(self.gaze, 0.0)
                    if gval > 0.55 and gval > cur_val + 0.10:
                        self.gaze = glabel
                    elif cur_val < 0.40:
                        self.gaze = None
            else:
                self.gaze = None
        elif kind == "dlib" and landmarks is not None:
            scores, blink, self.gaze = geometry_emotion_scores(landmarks, face_box)
        else:
            scores, blink, self.gaze = {e: 0.0 for e in EMOTIONS}, None, None
        events += self.emotion.update(t, scores, blink)
        return events

    @property
    def state_info(self):
        top_label, top_score = self.emotion.top_score
        return {
            "emotion": self.emotion.confirmed,
            "score": round(float(self.emotion.ema.get(self.emotion.confirmed, top_score)), 3),
            "top_emotion": top_label,
            "top_score": round(float(top_score), 3),
            "gaze": self.gaze,
            "eyes_closed": bool(self.emotion.eyes_closed),
            "drinking": self.drink.confidence if self.drink.active else None,
        }
