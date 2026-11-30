@echo off
title AR Hand Filter - Stop
echo ========================================
echo   AR Hand Filter - Stopping...
echo ========================================

:: Kill any running python process for main.py
taskkill /F /IM python.exe /FI "WINDOWTITLE eq AR Hand Filter*" >nul 2>&1

:: Also try killing by command line filter
wmic process where "commandline like '%%main.py%%' and name='python.exe'" call terminate >nul 2>&1

echo   Done.
timeout /t 2 >nul
