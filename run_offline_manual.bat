@echo off
setlocal
title VectorTrade Offline Dashboard
cd /d "%~dp0"
set "PYTHONPATH=%~dp0"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [ERROR] Project virtual environment not found at "%VENV_PY%".
    pause
    exit /b 1
)

echo ==============================================================================
echo   VectorTrade Offline Web Dashboard
echo ==============================================================================
echo   Python Runtime: %VENV_PY%
echo   Starting local Flask engine on http://localhost:30307...
echo   Press Ctrl+C in this terminal window to stop the server at any time.
echo ==============================================================================

for /f "tokens=5" %%a in ('netstat -a -n -o ^| findstr /c:":30307 " ^| findstr "LISTENING"') do (
    if not "%%a"=="0" (
        taskkill /F /PID %%a >nul 2>&1
    )
)

start "" "http://localhost:30307/global"
"%VENV_PY%" offline\app.py --host 0.0.0.0 --port 30307

pause
