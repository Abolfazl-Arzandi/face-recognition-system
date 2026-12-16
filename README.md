# سیستم تشخیص چهره — نسخه ۳

> **English:** Real-time face recognition & tracking system (Python + MediaPipe + dlib) with persistent per-person IDs, yawning/drinking activity detection, a database manager and a desktop UI. Full documentation below (in Persian).

هر آدمی که جلوی دوربین می‌آید یک **کد ثابت** می‌گیرد (`P-001`، `P-002`، …). شکل چهره‌اش (بردار ۱۲۸عددی) در `data/faces.json` ذخیره می‌شود، پس هر بار برگردد — حتی بعد از بستن برنامه — همان کد قبلی نمایش داده می‌شود. دور چهره دایره‌ی رنگی کشیده می‌شود و رنگش هم برای هر کد ثابت است.

نسخه‌ی ۳: **روان‌سازی کامل اجرا** (رفع تیکه‌تیکه شدن و قطع‌وصلی فریم‌ها)، حذف کامل لب‌خوانی، و تشخیص **خمیازه** و **آب‌خوردن/خوردن با دست**.

## اجرا

### رابط گرافیکی (پیشنهاد اصلی)
```bat
python face_system.py
```
یا روی `run_webcam.bat` دوبار کلیک کن.

در UI:
- **Start Camera / Stop** — روشن/خاموش کردن دوربین (کلیدهای میانبر: `Q` توقف، `S` عکس‌گرفتن)
- **Camera / Detector** — انتخاب وبکم و آشکارساز (MediaPipe پیشنهاد می‌شود)
- **Match tolerance / Detect every N frames** — تنظیم زنده‌ی آستانه و سرعت پردازش
- **Activity Detection** — وضعیت لحظه‌ای فعالیت نفر اصلی (خمیازه/آب‌خوردن) + کراپ زنده‌ی دهان + آخرین فعالیت با مدت
- **People** — لیست افراد با کد، مراجعات و آخرین دیدار؛ حذف هر نفر با ✕ و ریست کل دیتابیس
- **🗄 Database…** (هدر، منوی File یا `Ctrl+D`) — مدیریت کامل دیتابیس: مشاهده، حذف، ادغام، خروجی بکاپ، بازکردن پوشه — **حتی حین اجرای دوربین**
- **Event log** — همه‌ی رویدادها: ثبت/شناسایی نفر، بازیابی ترک، شروع/پایان خمیازه و آب‌خوردن با مدت

### حالت کنسولی
```bat
python face_system.py --cli
python face_system.py --image photo.jpg                 :: یک عکس
python face_system.py --video in.mp4 --output out.mp4   :: فایل ویدیو
python face_system.py --list                            :: لیست افراد
python face_system.py --delete P-003                    :: حذف یک نفر
python face_system.py --merge P-001 P-003               :: ادغام P-003 داخل P-001
python face_system.py --export-db backup.json           :: بکاپ از دیتابیس
python face_system.py --reset-db                        :: شروع از صفر
```

## چرا قبلاً تیکه‌تیکه کار می‌کرد و چه شد؟

سه علت اصلی داشت:
1. **embedding سنگین در هر فریم**: بردار چهره (dlib CNN) در هر راند تشخیص برای هر چهره محاسبه می‌شد، حتی وقتی چهره از قبل شناخته و ترک شده بود. حالا embedding فقط وقتی لازم است حساب می‌شود: برای چهره‌ی جدید/در حال تأیید، برای رفع ابهام بین دو ترک، و هر ~۱٫۵ ثانیه یک‌بار برای یادگیری نمای تازه.
2. **انباشت فریم در بافر دوربین**: وقتی پردازش عقب می‌ماند، فریم‌های قدیمی صف می‌شدند و تصویر با تأخیر و پرش جلو می‌رفت («قطع و وصل»). حالا بافر دوربین روی ۱ تنظیم شده و در UI پردازش روی **تازه‌ترین فریم** انجام می‌شود (نخ جدا برای گرفتن تصویر؛ فریم‌های میانی در صورت لزوم دور ریخته می‌شوند، نه اینکه صف شود).
3. **رسم سنگین در UI**: حالا نمایش حداکثر ۲۵ فریم در ثانیه است، فقط آخرین فریم از صف نمایش داده می‌شود (رویداد هیچ فریمی گم نمی‌شود)، و لیست افراد فقط هنگام تغییر واقعی بازسازی می‌شود.

ترکینگ مقاوم به حرکت (پیش‌بینی سرعت + Hungarian + تأیید چندفریمی + حافظه‌ی گمشده‌ی ۸ثانیه‌ای) مثل نسخه‌ی قبل سر جایش است؛ تطبیق اولیه با حرکت انجام می‌شود و embedding فقط برای ابهام‌ها و شناسایی هویت به کار می‌رود.

## تشخیص فعالیت — خمیازه و آب‌خوردن

- **خمیازه (YAWNING)**: دهان پهن و **پایدار** باز می‌ماند (ارتفاع خارجی دهان ≥ ~۰٫۱۰ عرض صورت و MAR ≥ ~۰٫۱۵ برای بیش از ۰٫۷ ثانیه). صحبت‌کردن بازشدن‌های کوتاه و نوسانی دارد و از شرط «پایداری» رد نمی‌شود.
- **آب‌خوردن/خوردن با دست (DRINKING)**: دست نزدیک دهان می‌آید (تشخیص دست MediaPipe) و/یا سر به عقب خم می‌شود (کوتاه‌شدن نسبت پیشانی–بینی به بینی–چانه نسبت به خط پایه‌ی خودِ نفر)، به‌صورت پایدار. اگر دست دیده شود برچسب با اطمینان بالا می‌آید؛ اگر فقط شیب سر دیده شود با علامت `؟` (اطمینان پایین) نمایش داده می‌شود.
- روی ویدیو به‌صورت برچسب رنگی زیر دایره‌ی هر نفر نمایش داده می‌شود و شروع/پایانش با مدت در لاگ ثبت می‌شود.

محدودیت‌ها: نور کافی و صورت در قاب لازم است؛ آب‌خوردن بدون دیده‌شدن دست (مثلاً لیوان از پایین قاب می‌آید) فقط از شیب سر حدس زده می‌شود و با `؟` مشخص است.

## نصب و مدل‌ها
```bat
pip install -r requirements.txt
```
دو فایل مدل داخل پوشه‌ی `models/` لازم است (لینک‌های رسمی MediaPipe — فایل‌ها در ریپو عمومی بارگذاری نشده‌اند):

- `face_landmarker.task` — تشخیص و لندمارک چهره — [دانلود](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
- `hand_landmarker.task` — تشخیص دست (برای آب‌خوردن؛ بدون آن برنامه با حدسِ شیب سر ادامه می‌دهد) — [دانلود](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)

```powershell
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile "models\face_landmarker.task"
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models\hand_landmarker.task"
```

## تنظیمات مهم

| گزینه CLI | پیش‌فرض | توضیح |
|---|---|---|
| `--detector` | `mediapipe` | `mediapipe` (مقاوم به زاویه/حرکت) یا `hog` |
| `--tolerance` | `0.55` | آستانه تطابق هویت |
| `--confirm-hits` | `5` | فریم تأیید قبل از ساخت کد |
| `--width` | `640` | عرض پردازش؛ کمترش روان‌تر روی سیستم ضعیف |
| `--process-every` | `2` | تشخیص چهره هر چند فریم یک‌بار |

اگر ویدیو باز هم کند بود: `Detect every N frames` را روی ۳ بگذار یا با `--width 480` اجرا کن. اگر کسی دو کد گرفت: Tolerance را بالا ببر (۰٫۶) یا با Database Manager ادغامش کن.

## 🔒 حریم خصوصی و داده‌ها

دیتابیس چهره‌ها (`data/faces.json` — شامل بردار embedding افراد)، خروجی‌ها (`output/`) و عکس نمونه‌ی تست (`tests/fixtures/frame_now.jpg`) به دلایل حریم خصوصی در این ریپوی عمومی قرار نگرفته‌اند و در `.gitignore` هستند. برنامه در اولین اجرا پوشه‌ی `data/` را خودش می‌سازد و دیتابیس خالی شروع می‌شود؛ برای اجرای `tests/test_tracker.py` کافی است یک عکس از چهره‌ی خودتان را با نام `frame_now.jpg` در `tests/fixtures/` بگذارید.

## تست‌ها
```bat
python tests/test_db.py            :: ثبات کد، حذف، ادغام، reload
python tests/test_activities.py    :: خمیازه در برابر صحبت، آب‌خوردن، هندسه دست
python tests/test_tracker.py       :: حرکت سریع + تغییر فاصله + غیبت/بازگشت + فلاش کوتاه
python tests/test_ui_smoke.py      :: ساخت UI، وبکم زنده، روانی فریم‌ها، حذف زنده، توقف تمیز
```

## 📄 لایسنس

MIT — متن کامل در [LICENSE](LICENSE).
