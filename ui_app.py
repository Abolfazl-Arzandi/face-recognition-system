#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
رابط گرافیکی سیستم تشخیص چهره — نسخه ۳
------------------------------------------
روان‌سازی اجرا:
  • نخ جدا برای گرفتن فریم از دوربین و پردازش فقط روی تازه‌ترین فریم
    (دیگر فریم‌ها صف نمی‌شوند و ویدیو عقب نمی‌ماند/تیکه‌تیکه نمی‌شود)
  • embedding سنگین فقط هنگام نیاز محاسبه می‌شود، نه در هر فریم
  • نمایش حداکثر ۲۵ فریم در ثانیه و فقط آخرین فریم از صف

قابلیت‌ها:
  • کد ثابت برای هر نفر + دایره‌ی رنگی دور چهره
  • حالت‌های چهره از تحلیل کل صورت: احساسات (شادی/غم/تعجب/عصبانیت/ترس/بیزاری/خنثی)،
    چشم بسته، جهت نگاه و آب‌خوردن/خوردن با دست (برچسب روی ویدیو + لاگ)
  • مدیریت دیتابیس: مشاهده/حذف/ادغام/خروجی افراد — حتی حین اجرای دوربین
"""

import gc
import os
import queue
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from tkinter import messagebox

import cv2
import customtkinter as ctk
from PIL import Image

from face_system import BASE_DIR, RecognitionEngine, color_for_code

OUTPUT_DIR = os.path.join(BASE_DIR, "output")


def bgr_to_hex(bgr):
    b, g, r = [int(v) for v in bgr]
    return f"#{r:02x}{g:02x}{b:02x}"


# ----------------------------------------------------------------------------
class Worker(threading.Thread):
    """
    پایپ‌لاین روان دو نخی:
      نخ گرفتن تصویر: دائم از دوربین می‌خواند و فقط «تازه‌ترین» فریم را نگه می‌دارد.
      نخ پردازش (همین کلاس): همان فریم تازه را پردازش می‌کند و در صف UI می‌گذارد.
    اگر پردازش کندتر از دوربین باشد، فریم‌های میانی دور ریخته می‌شوند — نه اینکه
    صف انباشته شود و تصویر با تأخیر و پرش جلو برود.
    """

    def __init__(self, db, camera, out_q, **engine_kw):
        super().__init__(daemon=True)
        self.db = db
        self.camera = camera
        self.out_q = out_q
        self.engine_kw = engine_kw
        self.stop_event = threading.Event()
        self.engine = None

    def _put(self, item):
        try:
            self.out_q.put_nowait(item)
        except queue.Full:
            try:
                self.out_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self.out_q.put_nowait(item)
            except queue.Full:
                pass

    def run(self):
        cond = threading.Condition()
        state = {"frame": None, "seq": 0, "done": False, "error": None}
        cap_thread = None
        try:
            self.engine = RecognitionEngine(self.db, **self.engine_kw)
            self._put(("ready", self.engine.detector.name))

            def capture_loop():
                # مالکیت VideoCapture فقط این نخ است (باز کردن، خواندن و آزاد کردن) —
                # جلوی deadlock هنگام توقف را می‌گیرد.
                cap = cv2.VideoCapture(self.camera)
                try:
                    if not cap.isOpened():
                        with cond:
                            state["error"] = f"Camera {self.camera} could not be opened."
                            state["done"] = True
                            cond.notify_all()
                        return
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        cap.set(cv2.CAP_PROP_FPS, 30)
                    except Exception:
                        pass
                    self._put(("started", None))
                    while not self.stop_event.is_set():
                        ok, frame = cap.read()
                        if not ok:
                            with cond:
                                state["error"] = "Camera disconnected / no frames."
                                state["done"] = True
                                cond.notify_all()
                            break
                        with cond:
                            state["frame"] = frame
                            state["seq"] += 1
                            cond.notify()
                finally:
                    cap.release()

            cap_thread = threading.Thread(target=capture_loop, daemon=True)
            cap_thread.start()

            processed_seq = 0
            ts_window = deque(maxlen=30)   # FPS از پنجره‌ی لغزان ۳۰ فریم اخیر (بدون جهش اول کار)
            while not self.stop_event.is_set():
                with cond:
                    cond.wait_for(lambda: state["seq"] > processed_seq or state["done"]
                                  or self.stop_event.is_set(), timeout=0.1)
                    if self.stop_event.is_set():
                        break
                    if state["done"]:
                        if state["error"]:
                            self._put(("error", state["error"]))
                        break
                    if state["seq"] <= processed_seq:
                        continue
                    frame = state["frame"]
                    processed_seq = state["seq"]
                raw = frame.copy()
                result = self.engine.process(frame, annotate=True)
                ts_window.append(time.time())
                if len(ts_window) >= 5:
                    span = ts_window[-1] - ts_window[0]
                    result.fps = (len(ts_window) - 1) / span if span > 0.05 else 0.0
                else:
                    result.fps = 0.0
                result.raw_frame = raw
                result.annotated = frame
                self._put(("frame", result))
        except Exception as e:  # noqa: BLE001
            self._put(("error", f"{type(e).__name__}: {e}"))
        finally:
            self.stop_event.set()
            with cond:
                cond.notify_all()
            if cap_thread is not None and cap_thread.is_alive():
                cap_thread.join(timeout=3.0)   # نخ گرفتن، دوربین را خودش آزاد می‌کند
            try:
                if self.engine is not None:
                    self.engine.close()
            except Exception:
                pass
            self._put(("ended", None))


# ----------------------------------------------------------------------------
class DatabaseManager(ctk.CTkToplevel):
    """پنجره‌ی دسترسی به دیتابیس: مشاهده، حذف و ادغام افراد — حتی حین اجرای دوربین."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Database Manager — People")
        self.geometry("800x580")
        self.minsize(640, 420)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=14, pady=(12, 4))
        ctk.CTkLabel(head, text="People in database", font=ctk.CTkFont(size=18, weight="bold")).pack(anchor="w")
        self.info_label = ctk.CTkLabel(head, text="", text_color="#94a3b8", font=ctk.CTkFont(size=12), justify="left")
        self.info_label.pack(anchor="w")

        self.rows_frame = ctk.CTkScrollableFrame(self, corner_radius=12)
        self.rows_frame.pack(fill="both", expand=True, padx=14, pady=(8, 6))

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", padx=14, pady=(0, 12))
        ctk.CTkButton(footer, text="↻ Refresh", width=100, fg_color="#334155", command=self.refresh_rows).pack(side="left")
        ctk.CTkButton(footer, text="Export Copy", width=110, fg_color="#334155", command=self.app._export_db).pack(side="left", padx=(8, 0))
        ctk.CTkButton(footer, text="Open Folder", width=110, fg_color="#334155", command=self.app._open_db_folder).pack(side="left", padx=(8, 0))
        ctk.CTkButton(footer, text="Close", width=90, command=self._on_close).pack(side="right")

        self.refresh_rows()
        self._auto_refresh()

    def _on_close(self):
        self.app.db_manager = None
        self.destroy()

    def _auto_refresh(self):
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        self.refresh_rows()
        self.after(2500, self._auto_refresh)

    def refresh_rows(self):
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        for child in self.rows_frame.winfo_children():
            child.destroy()
        db = self.app.db
        persons = sorted(list(db.persons), key=lambda p: p["code"])
        try:
            size_kb = os.path.getsize(db.path) / 1024 if os.path.exists(db.path) else 0.0
        except OSError:
            size_kb = 0.0
        self.info_label.configure(text=f"{len(persons)} people • database file {size_kb:.1f} KB\n{db.path}")
        if not persons:
            ctk.CTkLabel(self.rows_frame, text="No people in database.", text_color="#94a3b8").pack(anchor="w", padx=10, pady=12)
            return
        for p in persons:
            row = ctk.CTkFrame(self.rows_frame, fg_color="transparent")
            row.pack(fill="x", pady=4, padx=6)
            ctk.CTkLabel(row, text="●", font=ctk.CTkFont(size=18),
                         text_color=bgr_to_hex(color_for_code(p["code"]))).pack(side="left", padx=(6, 8))
            col = ctk.CTkFrame(row, fg_color="transparent")
            col.pack(side="left", fill="x", expand=True)
            ctk.CTkLabel(col, text=p["code"], font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w")
            ctk.CTkLabel(col, text=f"visits {p.get('visits', 1)}  •  face samples {len(p.get('embeddings', []))}  •  "
                                   f"frames {p.get('frames_seen', 0)}\nfirst {p.get('first_seen', '-')}  •  last {p.get('last_seen', '-')}",
                         text_color="#94a3b8", font=ctk.CTkFont(size=11), justify="left").pack(anchor="w")
            ctk.CTkButton(row, text="Delete", width=76, fg_color="#991b1b", hover_color="#7f1d1d",
                          command=lambda code=p["code"]: self.app._delete_person_live(code)).pack(side="right", padx=(0, 4))
            ctk.CTkButton(row, text="Merge…", width=80, fg_color="#334155",
                          command=lambda code=p["code"]: self._merge_dialog(code)).pack(side="right", padx=(0, 6))

    def _merge_dialog(self, drop_code):
        others = [p["code"] for p in self.app.db.persons if p["code"] != drop_code]
        if not others:
            messagebox.showinfo("Merge", "There is no other person to merge into.", parent=self)
            return
        win = ctk.CTkToplevel(self)
        win.title(f"Merge {drop_code}")
        win.geometry("340x170")
        win.transient(self)
        ctk.CTkLabel(win, text=f"Merge {drop_code} INTO:", font=ctk.CTkFont(weight="bold")).pack(pady=(16, 6))
        combo = ctk.CTkComboBox(win, values=others, state="readonly")
        combo.set(others[0])
        combo.pack(pady=(0, 12))

        def do_merge():
            if self.app._merge_persons_live(combo.get(), drop_code):
                win.destroy()
                self.refresh_rows()
        ctk.CTkButton(win, text="Merge", fg_color="#1f8a4c", command=do_merge).pack()


# ----------------------------------------------------------------------------
class FaceUI(ctk.CTk):
    def __init__(self, db, tolerance=0.55, proc_width=640, process_every=2,
                 min_face_w=55, detector_name="mediapipe", camera=0, confirm_hits=5):
        super().__init__()
        # GC چرخه‌ای خاموش: وگرنه ممکن است در نخ ورکر فونت Tk آزاد شود و
        # Font.__del__ از نخ اشتباه وارد Tcl شده و قفل کند (هنگ تصادفی هنگام توقف).
        # به‌جایش در _poll هر چند ثانیه یک‌بار روی نخ اصلی collect می‌کنیم.
        gc.disable()
        self._poll_count = 0
        self.db = db
        self.params = dict(tolerance=tolerance, proc_width=proc_width,
                           process_every=process_every, min_face_w=min_face_w,
                           detector_name=detector_name, confirm_hits=confirm_hits)
        self.camera_default = camera
        self.worker = None
        self.out_q = queue.Queue(maxsize=3)
        self._photo_ref = None
        self._last_result = None
        self._last_shown_t = 0.0
        self._disp_size = None
        self._needs_persons_refresh = False
        self.db_manager = None

        self.title("FaceID Studio")
        self.geometry("1440x860")
        self.minsize(1180, 700)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_header()
        self._build_main()
        self._build_log()
        self._build_menu()
        self._refresh_persons()
        self.log("Ready. Press Start Camera — new people get a persistent code (P-001, P-002, …).")
        self.log("Face states (emotion / eyes closed / gaze / drinking) are labelled on the video and logged automatically.")
        self.after(33, self._poll)

    # --- سازنده‌ها -----------------------------------------------------------
    def _build_header(self):
        header = ctk.CTkFrame(self, height=62, corner_radius=0)
        header.pack(fill="x")
        header.pack_propagate(False)
        left = ctk.CTkFrame(header, fg_color="transparent")
        left.pack(side="left", padx=18, pady=8)
        ctk.CTkLabel(left, text="FaceID Studio", font=ctk.CTkFont(size=21, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(left, text="Persistent face codes  •  Motion-robust tracking  •  Emotion & face-state detection",
                     text_color="#94a3b8", font=ctk.CTkFont(size=12)).pack(anchor="w")
        self.status_label = ctk.CTkLabel(header, text="●  OFFLINE", font=ctk.CTkFont(size=14, weight="bold"),
                                         text_color="#64748b")
        self.status_label.pack(side="right", padx=(20, 8))
        ctk.CTkButton(header, text="🗄  Database…", width=132, height=34, fg_color="#334155",
                      command=self._open_db_manager).pack(side="right", pady=12)

    def _build_menu(self):
        style = dict(bg="#1f2937", fg="#e5e7eb", activebackground="#2563eb",
                     activeforeground="white", borderwidth=0, relief="flat")
        menubar = tk.Menu(self, **style)
        filem = tk.Menu(menubar, tearoff=0, **style)
        filem.add_command(label="Start / Stop Camera", command=self._toggle_camera)
        filem.add_command(label="Screenshot  (S)", command=self._screenshot)
        filem.add_separator()
        filem.add_command(label="Database Manager…  (Ctrl+D)", command=self._open_db_manager)
        filem.add_command(label="Export Database Copy", command=self._export_db)
        filem.add_command(label="Open Database Folder", command=self._open_db_folder)
        filem.add_separator()
        filem.add_command(label="Exit", command=self._on_close)
        menubar.add_cascade(label="File", menu=filem)

        viewm = tk.Menu(menubar, tearoff=0, **style)
        viewm.add_command(label="Refresh People List", command=self._refresh_persons)
        viewm.add_command(label="Database Manager…", command=self._open_db_manager)
        menubar.add_cascade(label="View", menu=viewm)

        helpm = tk.Menu(menubar, tearoff=0, **style)
        helpm.add_command(label="How Face-State Detection Works", command=self._show_state_help)
        helpm.add_command(label="About", command=lambda: messagebox.showinfo(
            "About", "FaceID Studio (v3)\nPersistent codes per person,\nmotion-robust tracking,\nwhole-face emotion & state detection.",
            parent=self))
        menubar.add_cascade(label="Help", menu=helpm)
        self.config(menu=menubar)

    def _show_state_help(self):
        messagebox.showinfo("Face-State Detection — how it works",
                            "Whole-face analysis (brows, eyes, cheeks, mouth, jaw) via MediaPipe facial blendshapes:\n"
                            "• Emotions: Happy, Sad, Surprised, Angry, Fear, Disgust, Neutral (smoothed + confirmed over ~0.6s)\n"
                            "• Eyes closed (sustained blink) and gaze direction (up/down/left/right)\n"
                            "• Drinking/eating: hand to mouth and/or head tilts back\n\n"
                            "States appear as pills on the video and are written to the event log. "
                            "Neutral is the default — an emotion must pass its threshold to be shown.",
                            parent=self)

    def _build_main(self):
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.pack(fill="both", expand=True, padx=12, pady=(10, 6))
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=0)
        main.rowconfigure(0, weight=1)

        left = ctk.CTkFrame(main, corner_radius=16)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.video_label = ctk.CTkLabel(left, text="Camera is off\n\nPress “▶  Start Camera”",
                                        font=ctk.CTkFont(size=20), text_color="#94a3b8")
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=14, pady=(14, 8))

        stats = ctk.CTkFrame(left, fg_color="transparent")
        stats.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 12))
        for i in range(4):
            stats.columnconfigure(i, weight=1)
        self.stat_fps = self._stat_card(stats, 0, "FPS", "—")
        self.stat_faces = self._stat_card(stats, 1, "Faces in frame", "0")
        self.stat_known = self._stat_card(stats, 2, "Known people", str(len(self.db.persons)))
        self.stat_scan = self._stat_card(stats, 3, "Scanning…", "0")

        side = ctk.CTkFrame(main, width=356, corner_radius=16)
        side.grid(row=0, column=1, sticky="nsew")
        side.grid_propagate(False)

        ctk.CTkLabel(side, text="Camera & Engine", font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=16, pady=(14, 8))
        self.start_btn = ctk.CTkButton(side, text="▶   Start Camera", height=40,
                                       font=ctk.CTkFont(size=15, weight="bold"),
                                       fg_color="#1f8a4c", hover_color="#176b3b",
                                       command=self._toggle_camera)
        self.start_btn.pack(fill="x", padx=16)
        self.shot_btn = ctk.CTkButton(side, text="📸  Screenshot", height=34, command=self._screenshot)
        self.shot_btn.pack(fill="x", padx=16, pady=(8, 0))

        row = ctk.CTkFrame(side, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(10, 0))
        ctk.CTkLabel(row, text="Camera").pack(side="left")
        self.camera_combo = ctk.CTkComboBox(row, values=["0", "1", "2"], width=70, state="readonly")
        self.camera_combo.set(str(self.camera_default))
        self.camera_combo.pack(side="left", padx=(8, 18))
        ctk.CTkLabel(row, text="Detector").pack(side="left")
        self.detector_combo = ctk.CTkComboBox(row, values=["mediapipe", "hog"], width=120, state="readonly")
        self.detector_combo.set(self.params["detector_name"])
        self.detector_combo.pack(side="left", padx=(8, 0))

        self.tol_var = tk.DoubleVar(value=self.params["tolerance"])
        self._slider_row(side, "Match tolerance", self.tol_var, 0.40, 0.70, 0.01, "{:.2f}", self._on_tol)
        self.speed_var = tk.IntVar(value=self.params["process_every"])
        self._slider_row(side, "Detect every N frames", self.speed_var, 1, 4, 1, "{:.0f}", self._on_speed)

        self._divider(side)
        self._build_state_card(side)
        self._divider(side)
        self._build_people_card(side)

        self.bind_all("<Key-s>", lambda e: self._screenshot())
        self.bind_all("<Key-q>", lambda e: self._toggle_camera())
        self.bind_all("<Control-d>", lambda e: self._open_db_manager())

    def _stat_card(self, parent, col, title, value):
        f = ctk.CTkFrame(parent, corner_radius=12)
        f.grid(row=0, column=col, sticky="ew", padx=4)
        v = ctk.CTkLabel(f, text=value, font=ctk.CTkFont(size=22, weight="bold"))
        v.pack(pady=(8, 0))
        ctk.CTkLabel(f, text=title, text_color="#94a3b8", font=ctk.CTkFont(size=12)).pack(pady=(0, 8))
        return v

    def _slider_row(self, parent, title, var, lo, hi, step, fmt, cmd):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(10, 0))
        ctk.CTkLabel(row, text=title).pack(side="left")
        val = ctk.CTkLabel(row, text=fmt.format(var.get()), text_color="#7dd3fc",
                           font=ctk.CTkFont(weight="bold"))
        val.pack(side="right")
        slider = ctk.CTkSlider(parent, from_=lo, to=hi, number_of_steps=int(round((hi - lo) / step)),
                               variable=var, command=lambda v, val=val, fmt=fmt, cmd=cmd: (val.configure(text=fmt.format(v)), cmd(v)))
        slider.pack(fill="x", padx=16, pady=(2, 0))
        return slider

    def _divider(self, parent):
        ctk.CTkFrame(parent, height=2, fg_color="#334155").pack(fill="x", padx=16, pady=12)

    def _build_state_card(self, side):
        ctk.CTkLabel(side, text="Face State", font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=16)
        row = ctk.CTkFrame(side, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(6, 0))
        self.state_dot = ctk.CTkLabel(row, text="●", font=ctk.CTkFont(size=18), text_color="#94a3b8")
        self.state_dot.pack(side="left")
        self.state_emotion = ctk.CTkLabel(row, text="NEUTRAL", font=ctk.CTkFont(weight="bold", size=17),
                                          text_color="#94a3b8")
        self.state_emotion.pack(side="left", padx=(6, 0))
        self.state_detail = ctk.CTkLabel(side, text="Whole-face emotion, eyes-closed, gaze and drinking states appear here.",
                                         text_color="#94a3b8", font=ctk.CTkFont(size=12), justify="left",
                                         wraplength=320)
        self.state_detail.pack(anchor="w", padx=16, pady=(6, 0))
        self.state_last = ctk.CTkLabel(side, text="Last change: —", text_color="#64748b",
                                       font=ctk.CTkFont(size=11))
        self.state_last.pack(anchor="w", padx=16, pady=(4, 0))

    def _build_people_card(self, side):
        head = ctk.CTkFrame(side, fg_color="transparent")
        head.pack(fill="x", padx=16)
        ctk.CTkLabel(head, text="People", font=ctk.CTkFont(size=16, weight="bold")).pack(side="left")
        ctk.CTkButton(head, text="↻ Refresh", width=84, height=26, fg_color="#334155",
                      command=self._refresh_persons).pack(side="right")
        self.people_frame = ctk.CTkScrollableFrame(side, height=150, corner_radius=10)
        self.people_frame.pack(fill="x", padx=16, pady=(8, 0))
        self.reset_btn = ctk.CTkButton(side, text="Reset database (all codes)", height=32,
                                       fg_color="transparent", border_width=1, border_color="#b91c1c",
                                       text_color="#fca5a5", hover_color="#450a0a", command=self._reset_db)
        self.reset_btn.pack(fill="x", padx=16, pady=(8, 12))

    def _build_log(self):
        bottom = ctk.CTkFrame(self, corner_radius=14)
        bottom.pack(fill="x", padx=12, pady=(0, 12))
        ctk.CTkLabel(bottom, text="  Event log", font=ctk.CTkFont(size=13, weight="bold"),
                     text_color="#94a3b8").pack(anchor="w", pady=(6, 0))
        self.log_box = ctk.CTkTextbox(bottom, height=96, font=ctk.CTkFont(family="Consolas", size=11),
                                      wrap="word")
        self.log_box.pack(fill="x", padx=10, pady=(2, 8))
        self.log_box.configure(state="disabled")

    # --- لاگ و افراد ---------------------------------------------------------
    def log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_box.configure(state="normal")
        self.log_box.insert("end", f"[{ts}] {msg}\n")
        lines = int(self.log_box.index("end-1c").split(".")[0])
        if lines > 300:
            self.log_box.delete("1.0", f"{lines - 300}.0")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _refresh_persons(self):
        for child in self.people_frame.winfo_children():
            child.destroy()
        persons = sorted(list(self.db.persons), key=lambda p: p["code"])
        if not persons:
            ctk.CTkLabel(self.people_frame, text="No people registered yet.\nStart the camera and step in front of it.",
                         text_color="#94a3b8", justify="left").pack(anchor="w", padx=8, pady=8)
        for p in persons:
            row = ctk.CTkFrame(self.people_frame, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text="●", font=ctk.CTkFont(size=16),
                         text_color=bgr_to_hex(color_for_code(p["code"]))).pack(side="left", padx=(4, 6))
            col = ctk.CTkFrame(row, fg_color="transparent")
            col.pack(side="left", fill="x", expand=True)
            ctk.CTkLabel(col, text=p["code"], font=ctk.CTkFont(weight="bold", size=14)).pack(anchor="w")
            last = (p.get("last_seen") or "")[11:] or "—"
            ctk.CTkLabel(col, text=f"visits {p.get('visits', 1)}  •  views {len(p.get('embeddings', []))}  •  last {last}",
                         text_color="#94a3b8", font=ctk.CTkFont(size=11)).pack(anchor="w")
            ctk.CTkButton(row, text="✕", width=30, height=26, fg_color="#334155",
                          command=lambda code=p["code"]: self._delete_person(code)).pack(side="right")
        self.stat_known.configure(text=str(len(self.db.persons)))
        if self.db_manager is not None:
            try:
                self.db_manager.refresh_rows()
            except Exception:
                self.db_manager = None

    # --- دسترسی به دیتابیس (زنده، بدون توقف دوربین) ---------------------------
    def _engine(self):
        return self.worker.engine if (self.worker is not None and self.worker.engine is not None) else None

    def _delete_person_live(self, code, confirm=True) -> bool:
        if confirm and not messagebox.askyesno("Delete person",
                                               f"Delete {code} and all its face samples?\n"
                                               f"The person will get a NEW code next time they appear.", parent=self):
            return False
        if self.db.delete_person(code):
            eng = self._engine()
            if eng is not None:
                eng.invalidate_code(code)
            self.log(f"Deleted {code} from database.")
            self._refresh_persons()
            return True
        self.log(f"No such code in database: {code}")
        return False

    def _delete_person(self, code):
        self._delete_person_live(code, confirm=True)

    def _merge_persons_live(self, keep_code, drop_code) -> bool:
        if self.db.merge_persons(keep_code, drop_code):
            eng = self._engine()
            if eng is not None:
                eng.invalidate_code(drop_code)
            self.log(f"Merged {drop_code} into {keep_code}.")
            self._refresh_persons()
            return True
        self.log(f"Merge failed: {keep_code} / {drop_code}")
        return False

    def _reset_db(self):
        if not messagebox.askyesno("Reset database", "Delete ALL people and codes?\nThis cannot be undone.", parent=self):
            return
        self.db.reset()
        eng = self._engine()
        if eng is not None:
            eng.invalidate_all()
        self.log("Database reset. Codes restart from P-001.")
        self._refresh_persons()

    def _export_db(self):
        import shutil
        try:
            self.db.save()
            folder = os.path.join(BASE_DIR, "output", "backups")
            os.makedirs(folder, exist_ok=True)
            dest = os.path.join(folder, f"faces_backup_{datetime.now():%Y%m%d_%H%M%S}.json")
            shutil.copyfile(self.db.path, dest)
            self.log(f"Database backup exported: {dest} ({len(self.db.persons)} people)")
            return dest
        except Exception as e:  # noqa: BLE001
            self.log(f"Export failed: {e}")
            return None

    def _open_db_folder(self):
        folder = os.path.dirname(os.path.abspath(self.db.path))
        try:
            if os.name == "nt":
                os.startfile(folder)   # noqa: S606
            else:
                self.log(f"Database folder: {folder}")
        except Exception as e:  # noqa: BLE001
            self.log(f"Database folder: {folder} ({e})")

    def _open_db_manager(self):
        if self.db_manager is not None:
            try:
                if self.db_manager.winfo_exists():
                    self.db_manager.lift()
                    self.db_manager.focus_force()
                    return
            except tk.TclError:
                self.db_manager = None
        self.db_manager = DatabaseManager(self)

    # --- کنترل دوربین ---------------------------------------------------------
    def _toggle_camera(self):
        if self.worker is not None and self.worker.is_alive():
            self.worker.stop_event.set()
            self.start_btn.configure(text="Stopping…", state="disabled")
            self.log("Stopping camera…")
            return
        kw = dict(self.params)
        kw["detector_name"] = self.detector_combo.get()
        kw["tolerance"] = float(self.tol_var.get())
        kw["process_every"] = int(self.speed_var.get())
        try:
            cam = int(self.camera_combo.get())
        except Exception:
            cam = 0
        self.out_q = queue.Queue(maxsize=3)
        self.worker = Worker(self.db, cam, self.out_q, **kw)
        self.worker.start()
        self.start_btn.configure(text="■   Stop Camera", fg_color="#b91c1c", hover_color="#991b1b")
        self.camera_combo.configure(state="disabled")
        self.detector_combo.configure(state="disabled")
        self.log(f"Starting camera {cam} (detector: {kw['detector_name']})…")

    def _on_tol(self, v):
        self.params["tolerance"] = float(v)
        if self.worker is not None and self.worker.engine is not None:
            self.worker.engine.tolerance = float(v)

    def _on_speed(self, v):
        self.params["process_every"] = int(v)
        if self.worker is not None and self.worker.engine is not None:
            self.worker.engine.process_every = max(1, int(v))

    def _screenshot(self):
        if self._last_result is None:
            self.log("Screenshot: no frame yet (start the camera first)."); return
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        name = os.path.join(OUTPUT_DIR, f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png")
        cv2.imwrite(name, self._last_result.annotated)
        self.log(f"Screenshot saved: {name}")

    def _camera_ended(self):
        self.status_label.configure(text="●  OFFLINE", text_color="#64748b")
        if self.worker is not None:
            self.worker = None
        self.start_btn.configure(text="▶   Start Camera", fg_color="#1f8a4c",
                                 hover_color="#176b3b", state="normal")
        self.camera_combo.configure(state="readonly")
        self.detector_combo.configure(state="readonly")
        self.state_dot.configure(text_color="#94a3b8")
        self.state_emotion.configure(text="NEUTRAL", text_color="#94a3b8")
        self.stat_fps.configure(text="—")
        self._refresh_persons()

    # --- حالت چهره ---------------------------------------------------------------
    _EMOTION_COLORS = {"HAPPY": "#4ade80", "SAD": "#60a5fa", "SURPRISED": "#c084fc",
                       "ANGRY": "#f87171", "FEAR": "#fb923c", "DISGUST": "#a3e635", "NEUTRAL": "#94a3b8"}

    def _update_state_card(self, result):
        states = getattr(result, "states", {}) or {}
        confirmed = [v for v in result.tracks if v.state == "confirmed"]
        primary_id = None
        if confirmed:
            primary_id = max(confirmed, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1])).track_id
        st = states.get(primary_id) if primary_id is not None else None
        if st is None and states:
            st = next(iter(states.values()))
        if st:
            emo = st.get("emotion") or "NEUTRAL"
            color = self._EMOTION_COLORS.get(emo, "#94a3b8")
            self.state_dot.configure(text_color=color)
            self.state_emotion.configure(text=emo, text_color=color)
            parts = []
            if st.get("drinking"):
                parts.append("Drinking" + ("?" if st["drinking"] == "low" else ""))
            if st.get("eyes_closed"):
                parts.append("Eyes closed")
            if st.get("gaze"):
                parts.append(st["gaze"])
            detail = f"{st.get('code') or 'Scanning'} • top: {st.get('top_emotion')} {st.get('top_score', 0):.0%}"
            if parts:
                detail += "  •  " + " • ".join(parts)
            self.state_detail.configure(text=detail)
        else:
            self.state_dot.configure(text_color="#94a3b8")
            self.state_emotion.configure(text="NEUTRAL", text_color="#94a3b8")

    # --- حلقه‌ی اصلی UI ------------------------------------------------------------
    _PERSON_EVENTS = {"new_person", "recognized", "recovered", "merged_duplicate", "invalidated", "expired"}

    def _handle_events(self, result):
        for ev in result.events:
            code = ev.get("code") or ""
            t = ev["type"]
            if t == "new_person":
                self.log(f"★ New person registered: {code}")
            elif t == "recognized":
                self.log(f"Recognized returning person: {code} (dist {ev.get('dist')})")
            elif t == "recovered":
                self.log(f"Track recovered after movement/occlusion: {code}")
            elif t == "merged_duplicate":
                self.log(f"Duplicate candidate merged into {code} (no new code created)")
            elif t == "lost":
                self.log(f"Track lost: {code or '(unconfirmed)'}")
            elif t == "expired":
                self.log(f"Track expired: {code or '(unconfirmed)'}")
            elif t == "invalidated":
                self.log(f"Track reset to scanning (person deleted/reset): {code}")
            elif t == "emotion":
                emo = ev.get("emotion", "")
                self.log(f"Emotion → {emo}: {code} (score {ev.get('score')})")
                self.state_last.configure(text=f"Last change: {emo} • {code or '—'} • {datetime.now():%H:%M:%S}")
            elif t == "eyes_closed_start":
                self.log(f"Eyes closed: {code}")
            elif t == "eyes_closed_end":
                self.log(f"Eyes opened: {code} — closed for {ev.get('duration')}s")
            elif t == "drink_start":
                conf = "high confidence" if ev.get("confidence") == "high" else "low confidence (no hand visible)"
                self.log(f"🥤 Drinking/eating started: {code} ({conf})")
            elif t == "drink_end":
                self.log(f"Drinking/eating ended: {code} — duration {ev.get('duration')}s")
                self.state_last.configure(text=f"Last change: Drinking {ev.get('duration')}s • {code}")
            if t in self._PERSON_EVENTS:
                self._needs_persons_refresh = True

    def _poll(self):
        try:
            self._poll_count += 1
            if self._poll_count % 150 == 0:
                gc.collect()   # فقط روی نخ اصلی — برای اشیای Tk امن است
            latest = None
            end = time.time() + 0.05
            while time.time() < end:
                try:
                    kind, payload = self.out_q.get_nowait()
                except queue.Empty:
                    break
                if kind == "ready":
                    self.status_label.configure(text="●  LOADING…", text_color="#facc15")
                    self.log(f"Detector ready: {payload}")
                elif kind == "started":
                    self.status_label.configure(text="●  LIVE", text_color="#4ade80")
                elif kind == "error":
                    self.log(f"Error: {payload}")
                    if self.worker is not None and not self.worker.is_alive():
                        self._camera_ended()
                elif kind == "ended":
                    self._camera_ended()
                elif kind == "frame":
                    self._handle_events(payload)   # رویداد هیچ فریمی گم نمی‌شود
                    latest = payload               # ولی برای نمایش فقط آخرین فریم
            if latest is not None:
                now = time.monotonic()
                if now - self._last_shown_t >= 0.04:   # حداکثر ~۲۵fps نمایش — روان و سبک
                    self._last_shown_t = now
                    self._show_frame(latest)
        finally:
            if self.winfo_exists():
                self.after(33, self._poll)

    def _show_frame(self, result):
        self._last_result = result
        frame = result.annotated
        h, w = frame.shape[:2]
        box_w = max(320, self.video_label.winfo_width())
        box_h = max(240, self.video_label.winfo_height())
        scale = min(box_w / w, box_h / h)
        nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
        if (nw, nh) != self._disp_size or self._photo_ref is None:
            self._disp_size = (nw, nh)
        rgb = cv2.cvtColor(cv2.resize(frame, (nw, nh)), cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        self._photo_ref = ctk.CTkImage(light_image=pil, dark_image=pil, size=(nw, nh))
        self.video_label.configure(image=self._photo_ref, text="")
        self.stat_fps.configure(text=f"{result.fps:.1f}")
        self.stat_faces.configure(text=str(result.n_confirmed + result.n_candidates))
        self.stat_scan.configure(text=str(result.n_candidates))
        self.stat_known.configure(text=str(result.n_known))
        self._update_state_card(result)
        if self._needs_persons_refresh:
            self._needs_persons_refresh = False
            self._refresh_persons()

    def _on_close(self):
        if self.worker is not None and self.worker.is_alive():
            self.worker.stop_event.set()
        try:
            self.db.save()
        except Exception:
            pass
        self.destroy()


def run_ui(db, tolerance=0.55, proc_width=640, process_every=2, min_face_w=55,
           detector_name="mediapipe", camera=0, confirm_hits=5):
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    app = FaceUI(db, tolerance=tolerance, proc_width=proc_width, process_every=process_every,
                 min_face_w=min_face_w, detector_name=detector_name,
                 camera=camera, confirm_hits=confirm_hits)
    app.mainloop()
    return 0


if __name__ == "__main__":
    from face_system import FaceDatabase, DEFAULT_DB
    run_ui(FaceDatabase(DEFAULT_DB))
