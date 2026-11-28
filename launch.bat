@echo off
title YouTube AI Summarizer
echo ========================================================
echo        Starting YouTube AI Summarizer
echo ========================================================
echo.

cd /d "%~dp0backend"

:: Activate virtual environment
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
) else (
    echo [ERROR] Virtual environment 'venv' not found in backend folder!
    pause
    exit /b
)

:: Automatically open browser
start "" http://localhost:8000

:: Launch Uvicorn on 0.0.0.0 so other devices on your Wi-Fi can connect
echo Starting server on http://localhost:8000 ...
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

pause
