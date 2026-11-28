@echo off
title YouTube AI Summarizer
echo ========================================================
echo        Starting YouTube AI Summarizer Backend
echo ========================================================
echo.

cd /d "%~dp0"

:: Activate virtual environment
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
) else (
    echo [ERROR] Virtual environment 'venv' not found!
    pause
    exit /b
)

:: Open the browser after 2 seconds
start "" http://localhost:8000

:: Launch Uvicorn on 0.0.0.0 so other devices on your Wi-Fi can connect
echo Starting server on http://localhost:8000 ...
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

pause
