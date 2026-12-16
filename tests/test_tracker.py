"""
تست ترکینگ مقاوم به جابه‌جایی:
  • حرکت سریع (پرش‌های بزرگ بین فریم‌ها، IoU تقریباً صفر)
  • تغییر فاصله (کوچک/بزرگ شدن چهره)
  • غیبت طولانی و برگشتن از جای دیگر قاب
  • فلاش کوتاه چهره (نباید کد بسازد)
انتظار: در کل تست فقط یک نفر و یک کد ساخته شود و بعد از غیبت همان کد برگردد.
"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from face_system import FaceDatabase, RecognitionEngine  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
PHOTO = os.path.join(BASE, "fixtures", "frame_now.jpg")


def make_canvas():
    canvas = np.full((480, 640, 3), (45, 42, 55), dtype=np.uint8)
    for y in range(480):
        canvas[y, :] = (45 + y // 12, 42, 55)
    return canvas


def paste(canvas, crop, x, y, scale=1.0):
    out = canvas.copy()
    w = max(20, int(crop.shape[1] * scale)); h = max(20, int(crop.shape[0] * scale))
    resized = cv2.resize(crop, (w, h))
    x, y = int(x), int(y)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(out.shape[1], x + w), min(out.shape[0], y + h)
    if x2 <= x1 or y2 <= y1:
        return out
    out[y1:y2, x1:x2] = resized[y1 - y:y2 - y, x1 - x:x2 - x]
    return out


def run_sequence(engine, frames, codes_seen):
    events_all = []
    result = None
    for fr in frames:
        result = engine.process(fr, annotate=False)
        events_all.extend(result.events)
        for v in result.tracks:
            if v.state == "confirmed" and v.code:
                codes_seen.add(v.code)
    return result, events_all


def main():
    photo = cv2.imread(PHOTO)
    assert photo is not None, f"عکس تست پیدا نشد: {PHOTO}"
    # باکس چهره از تست واقعی قبلی روی همین عکس: (272,227)-(423,411) با حاشیه
    crop = photo[195:440, 245:450].copy()

    tmp = tempfile.mkdtemp()

    # --- بخش ۱: فلاش کوتاه نباید کد بسازد -----------------------------------
    db1 = FaceDatabase(os.path.join(tmp, "flash.json"))
    eng1 = RecognitionEngine(db1, tolerance=0.55, proc_width=640, process_every=1,
                             detector_name="mediapipe", confirm_hits=5)
    frames = [paste(make_canvas(), crop, 220, 120)] * 2 + [make_canvas()] * 5
    run_sequence(eng1, frames, set())
    assert len(db1.persons) == 0, db1.persons
    eng1.close()
    print("OK بخش فلاش: چهره‌ی ۲فریمی کد نساخت.")

    # --- بخش ۲: حرکت سریع + تغییر فاصله + غیبت + بازگشت ----------------------
    db = FaceDatabase(os.path.join(tmp, "move.json"))
    engine = RecognitionEngine(db, tolerance=0.55, proc_width=640, process_every=1,
                               detector_name="mediapipe", confirm_hits=5)
    codes_seen, all_events = set(), []

    # فاز A: حرکت آهسته به راست
    frames = [paste(make_canvas(), crop, 60 + i * 9, 110) for i in range(15)]
    _, ev = run_sequence(engine, frames, codes_seen); all_events += ev

    # فاز B: پرش‌های سریع به چپ (جابه‌جایی ۶۵ پیکسل در هر فریم)
    frames = [paste(make_canvas(), crop, 430 - i * 65, 130) for i in range(6)]
    _, ev = run_sequence(engine, frames, codes_seen); all_events += ev

    # فاز C: تغییر فاصله (کوچک سپس بزرگ) با پرش مکانی
    frames = [paste(make_canvas(), crop, 380, 90, 0.68),
              paste(make_canvas(), crop, 120, 180, 1.28),
              paste(make_canvas(), crop, 300, 60, 0.82),
              paste(make_canvas(), crop, 90, 150, 1.15)] * 3
    _, ev = run_sequence(engine, frames, codes_seen); all_events += ev

    # فاز D: غیبت طولانی (از grace رد می‌شود، ولی در حافظه‌ی dormant می‌ماند)
    frames = [make_canvas()] * 35
    _, ev = run_sequence(engine, frames, codes_seen); all_events += ev

    # فاز E: بازگشت از گوشه‌ی مخالف قاب
    frames = [paste(make_canvas(), crop, 420 - i * 12, 190) for i in range(12)]
    result, ev = run_sequence(engine, frames, codes_seen); all_events += ev

    new_persons = [e for e in all_events if e["type"] == "new_person"]
    print("رویدادهای مهم:", [(e["type"], e.get("code")) for e in all_events
                             if e["type"] in ("new_person", "recognized", "recovered", "merged_duplicate")])
    print("افراد دیتابیس:", [p["code"] for p in db.persons], "| کدهای دیده‌شده:", codes_seen)
    engine.close()

    assert len(db.persons) == 1, f"باید دقیقاً یک نفر در دیتابیس باشد، هست: {[p['code'] for p in db.persons]}"
    assert len(new_persons) == 1, f"باید فقط یک بار کد جدید ساخته شود: {new_persons}"
    assert len(codes_seen) == 1, f"در کل ویدیو فقط یک کد باید دیده شود: {codes_seen}"
    assert any(e["type"] == "recovered" for e in all_events), "بعد از غیبت باید recovered داشته باشیم"
    assert result is not None and any(v.state == "confirmed" for v in result.tracks), result
    print("OK بخش حرکت: با پرش سریع، تغییر فاصله و غیبت/بازگشت، کد ثابت ماند و تکراری ساخته نشد.")


if __name__ == "__main__":
    main()
