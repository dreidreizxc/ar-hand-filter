@echo off
title AR Hand Filter
cd /d "%~dp0"
echo ========================================
echo   AR Hand Filter - Starting...
echo ========================================

:: Bootstrap the virtual environment on first run
if not exist "venv\Scripts\python.exe" (
    echo   Creating virtual environment...
    python -m venv venv
    if not exist "venv\Scripts\python.exe" (
        echo   ERROR: could not create venv. Is Python installed and on PATH?
        pause
        exit /b 1
    )
    echo   Installing dependencies...
    "venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
    "venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt
)

:: Run the application with the venv interpreter (no activation needed)
"venv\Scripts\python.exe" main.py %*

echo.
echo ========================================
echo   AR Hand Filter - Stopped
echo ========================================
pause
