@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem رابط گرافیکی نسخه ۲ — برای حالت کنسولی قدیمی از دستور زیر استفاده کن:  python face_system.py --cli
python face_system.py
pause
