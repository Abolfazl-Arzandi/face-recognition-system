"""اسموک تست UI: ساخت پنجره، روشن‌کردن دوربین، دریافت فریم، خاموش‌کردن تمیز."""
import os
import sys
import tempfile
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import customtkinter as ctk  # noqa: E402
import numpy as np  # noqa: E402
from face_system import FaceDatabase  # noqa: E402
from ui_app import FaceUI  # noqa: E402


def pump(app, seconds, condition):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        if condition():
            return True
        time.sleep(0.05)
    return condition()


def main():
    ctk.set_appearance_mode("dark")
    db = FaceDatabase(os.path.join(tempfile.mkdtemp(), "ui_test.json"))
    fake = np.random.default_rng(7).normal(size=128)
    fake_person = db.add_person(fake / np.linalg.norm(fake))   # نفر فیک برای تست حذف زنده
    app = FaceUI(db, detector_name="mediapipe", camera=0)
    app.withdraw()
    app.update()

    app._toggle_camera()   # Start
    got = pump(app, 20, lambda: app._last_result is not None and app._photo_ref is not None)
    assert got, "هیچ فریمی از موتور به UI نرسید"
    # صبر کن FPS از فاز لود مدل رد شود و به مقدار واقعی برسد
    pump(app, 15, lambda: (app._last_result is not None and app._last_result.fps > 1.0))
    fps_text = app.stat_fps.cget("text")
    faces_text = app.stat_faces.cget("text")
    print(f"UI frame received. FPS stat={fps_text} Faces stat={faces_text} "
          f"confirmed={app._last_result.n_confirmed} known={app._last_result.n_known}")
    assert fps_text not in ("—", "", "0"), fps_text
    assert hasattr(app._last_result, "states"), "نتیجه موتور باید states (حالت چهره) داشته باشد"

    # روانی: شمارنده فریم موتور باید در ۲٫۵ ثانیه به‌طور پیوسته جلو برود (نه فریز/تیکه‌تیکه)
    idx1 = app._last_result.frame_idx
    advanced = pump(app, 3.0, lambda: app._last_result is not None
                    and app._last_result.frame_idx > idx1 + 15)
    assert advanced, f"فریم‌ها جلو نرفتند: {idx1} -> {app._last_result.frame_idx}"
    print(f"Smoothness: frame_idx {idx1} -> {app._last_result.frame_idx} advanced OK")

    # --- پنجره مدیریت دیتابیس + حذف زنده حین اجرای دوربین -------------------
    app._open_db_manager()
    pump(app, 1.0, lambda: app.db_manager is not None and app.db_manager.winfo_exists())
    assert app.db_manager is not None, "پنجره Database Manager باز نشد"
    app.db_manager.refresh_rows()

    deleted = app._delete_person_live(fake_person["code"], confirm=False)
    assert deleted and db.get(fake_person["code"]) is None, "حذف زنده کار نکرد"
    assert app.worker is not None and app.worker.is_alive(), "دوربین نباید با حذف متوقف شود"
    still_running = pump(app, 3.0, lambda: app._last_result is not None and app._last_result.fps > 1.0)
    assert still_running, "بعد از حذف، فریم‌ها متوقف شدند"

    dest = app._export_db()
    assert dest and os.path.exists(dest), f"خروجی دیتابیس ساخته نشد: {dest}"
    app.db_manager._on_close()
    pump(app, 0.5, lambda: app.db_manager is None)
    assert app.db_manager is None

    app._toggle_camera()   # Stop
    ended = pump(app, 12, lambda: app.worker is None)
    assert ended, "UI هنگام توقف دوربین هنگ کرد / ended پردازش نشد"
    assert app.start_btn.cget("text").startswith("▶"), app.start_btn.cget("text")

    app.destroy()
    print("OK: اسموک تست UI پاس شد (ساخت پنجره + وبکم + فریم + توقف تمیز).")


if __name__ == "__main__":
    main()
