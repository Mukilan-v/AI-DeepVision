@echo off
cd /d "%~dp0"
echo Starting Deep Vision Crowd Monitor at http://127.0.0.1:5050
".venv\Scripts\python.exe" app.py
pause
