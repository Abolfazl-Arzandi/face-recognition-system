"""تست حالت‌های چهره: امتیاز احساسات از blendshape، تأیید پایداری، هندسه ۶۸نقطه‌ای، آب‌خوردن."""
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from activities import (DrinkDetector, EmotionTracker, blendshape_emotion_scores,
                        gaze_from_blendshapes, geometry_emotion_scores,
                        hand_near_mouth, mouth_features)  # noqa: E402

BOX = [50, 30, 250, 210]   # face_w = 200


def fake_mp(inner_h=4, outer_h=10, forehead_y=40):
    lm = np.zeros((478, 2))
    lm[61] = [80, 120]; lm[291] = [220, 120]
    lm[13] = [150, 120 - inner_h / 2]; lm[14] = [150, 120 + inner_h / 2]
    lm[0] = [150, 120 - outer_h / 2]; lm[17] = [150, 120 + outer_h / 2]
    lm[10] = [150, forehead_y]; lm[1] = [150, 95]; lm[152] = [150, 190]
    return lm


def feat(**kw):
    f = mouth_features(fake_mp(**kw), "mp", BOX)
    assert f is not None
    return f


def scores_of(**blend):
    return blendshape_emotion_scores(blend)


def main():
    # ── ۱) امتیاز احساسات از blendshape (کل صورت) ──────────────────────────
    s = scores_of(mouthSmileLeft=0.85, mouthSmileRight=0.85, cheekSquintLeft=0.5,
                  cheekSquintRight=0.5, mouthDimpleLeft=0.4, mouthDimpleRight=0.4)
    assert max(s, key=s.get) == "HAPPY" and s["HAPPY"] > 0.6, s
    s = scores_of(browInnerUp=0.75, mouthFrownLeft=0.6, mouthFrownRight=0.6,
                  browOuterUpLeft=0.5, browOuterUpRight=0.5)
    assert max(s, key=s.get) == "SAD" and s["SAD"] > 0.5, s
    s = scores_of(browOuterUpLeft=0.8, browOuterUpRight=0.8, eyeWideLeft=0.75,
                  eyeWideRight=0.75, jawOpen=0.7)
    assert max(s, key=s.get) == "SURPRISED" and s["SURPRISED"] > 0.6, s
    s = scores_of(browDownLeft=0.85, browDownRight=0.85, eyeSquintLeft=0.7,
                  eyeSquintRight=0.7, mouthPressLeft=0.6, mouthPressRight=0.6)
    assert max(s, key=s.get) == "ANGRY" and s["ANGRY"] > 0.6, s
    s = scores_of(noseSneerLeft=0.85, noseSneerRight=0.85, browDownLeft=0.4,
                  browDownRight=0.4, mouthUpperUpLeft=0.5, mouthUpperUpRight=0.5)
    assert max(s, key=s.get) == "DISGUST" and s["DISGUST"] > 0.55, s
    s = scores_of()
    assert all(v < 0.38 for k, v in s.items() if k != "NEUTRAL"), s   # چهره خالی → خنثی

    # جهت نگاه
    assert gaze_from_blendshapes({"eyeLookUpLeft": 0.8, "eyeLookUpRight": 0.8}) == "Looking up"
    assert gaze_from_blendshapes({"eyeLookOutRight": 0.8, "eyeLookInLeft": 0.8}) == "Looking left"
    assert gaze_from_blendshapes({}) is None

    # ── ۲) تأیید پایداری احساس در EmotionTracker ───────────────────────────
    happy = {"HAPPY": 0.8, "SAD": 0.05, "SURPRISED": 0.05, "ANGRY": 0.05,
             "FEAR": 0.05, "DISGUST": 0.05, "NEUTRAL": 0.1}
    tr = EmotionTracker()
    events, t = [], 0.0
    for _ in range(40):
        events += tr.update(t, happy); t += 0.033
    assert tr.confirmed == "HAPPY" and len([e for e in events if e["type"] == "emotion"]) == 1, events

    # نوسانی (شادی/غم متناوب سریع) نباید تأیید شود
    sad = dict(happy, HAPPY=0.05, SAD=0.8)
    tr2, events2, t = EmotionTracker(), [], 0.0
    for _ in range(8):
        for _ in range(6):
            events2 += tr2.update(t, happy); t += 0.033
        for _ in range(6):
            events2 += tr2.update(t, sad); t += 0.033
    assert tr2.confirmed == "NEUTRAL" and not events2, events2

    # چشم بسته‌ی پایدار
    tr3, events3, t = EmotionTracker(), [], 0.0
    neutral = {e: 0.0 for e in happy}
    for _ in range(40):
        events3 += tr3.update(t, neutral, blink=0.9); t += 0.033
    assert tr3.eyes_closed and any(e["type"] == "eyes_closed_start" for e in events3), events3
    for _ in range(30):
        events3 += tr3.update(t, neutral, blink=0.05); t += 0.033
    ends = [e for e in events3 if e["type"] == "eyes_closed_end"]
    assert ends and ends[0]["duration"] > 0.5, events3

    # ── ۳) fallback هندسی ۶۸نقطه‌ای ─────────────────────────────────────────
    def make68(corner_y=170, brow_y=82, half_h=8):
        lm = np.zeros((68, 2))
        lm[8] = [100, 230]
        lm[19] = [70, brow_y]; lm[24] = [130, brow_y]
        lm[36] = [55, 100]; lm[37] = [65, 100 - half_h]; lm[38] = [80, 100 - half_h]
        lm[39] = [90, 100]; lm[40] = [80, 100 + half_h]; lm[41] = [65, 100 + half_h]
        lm[42] = [110, 100]; lm[43] = [120, 100 - half_h]; lm[44] = [135, 100 - half_h]
        lm[45] = [145, 100]; lm[46] = [135, 100 + half_h]; lm[47] = [120, 100 + half_h]
        lm[33] = [100, 140]
        lm[48] = [70, corner_y]; lm[54] = [130, corner_y]
        lm[51] = [100, 168]; lm[57] = [100, 180]
        return lm

    box68 = [0, 0, 200, 240]
    s_happy, blink_h, _ = geometry_emotion_scores(make68(corner_y=158), box68)
    assert max(s_happy, key=s_happy.get) == "HAPPY" and s_happy["HAPPY"] > 0.5, s_happy
    s_sad, _, _ = geometry_emotion_scores(make68(corner_y=186, brow_y=78), box68)
    assert max(s_sad, key=s_sad.get) == "SAD" and s_sad["SAD"] >= 0.38, s_sad
    _, blink_closed, _ = geometry_emotion_scores(make68(half_h=1), box68)
    assert blink_closed > 0.6, blink_closed

    # ── ۴) آب‌خوردن: شیب سر + دست نزدیک دهان (پایدار) ──────────────────────
    drink = DrinkDetector()
    ev, tval = [], 0.0
    for _ in range(40):
        ev += drink.update(tval, feat(), hand_near=False, hand_available=True); tval += 0.033
    assert not drink.active
    for _ in range(45):
        ev += drink.update(tval, feat(inner_h=16, outer_h=24, forehead_y=72),
                           hand_near=True, hand_available=True); tval += 0.033
    starts = [e for e in ev if e["type"] == "drink_start"]
    assert len(starts) == 1 and starts[0]["confidence"] == "high" and drink.active, ev
    for _ in range(30):
        ev += drink.update(tval, feat(), hand_near=False, hand_available=True); tval += 0.033
    assert len([e for e in ev if e["type"] == "drink_end"]) == 1, ev

    # دستِ کوتاه نباید فعال شود؛ دستِ پایدار بله
    d2, ev2, t2 = DrinkDetector(), [], 0.0
    for _ in range(40):
        ev2 += d2.update(t2, feat(), hand_near=False, hand_available=True); t2 += 0.033
    for _ in range(5):
        ev2 += d2.update(t2, feat(), hand_near=True, hand_available=True); t2 += 0.033
    assert not any(e["type"] == "drink_start" for e in ev2), ev2
    for _ in range(60):
        ev2 += d2.update(t2, feat(), hand_near=True, hand_available=True); t2 += 0.033
    assert any(e["type"] == "drink_start" for e in ev2), ev2

    # ── ۵) هندسه‌ی دست نزدیک دهان ───────────────────────────────────────────
    mouth = [100, 100, 200, 130]
    hand_in = np.zeros((21, 2)); hand_in[:] = [150, 115]
    hand_far = np.zeros((21, 2)); hand_far[:] = [420, 320]
    hand_tip = np.zeros((21, 2)); hand_tip[:] = [320, 260]; hand_tip[8] = [180, 135]
    assert hand_near_mouth([hand_in], mouth, 200)[0] is True
    assert hand_near_mouth([hand_far], mouth, 200)[0] is False
    assert hand_near_mouth([hand_tip], mouth, 200)[0] is True
    assert hand_near_mouth([], mouth, 200)[0] is False

    print("OK: همه تست‌های حالت چهره پاس شدند (احساسات، پایداری، هندسه، چشم، آب‌خوردن).")


if __name__ == "__main__":
    main()
