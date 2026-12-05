@echo off
setlocal EnableDelayedExpansion
title VectorTrade Launcher (Offline + Online)
cd /d "%~dp0"
set "PYTHONPATH=%~dp0"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [ERROR] Project virtual environment not found at "%VENV_PY%".
    echo         Please ensure D:\Master_Folder\vectorTrade\.venv exists.
    pause
    exit /b 1
)

echo ==============================================================================
echo   VectorTrade Unified Launcher (Offline + Online)
echo ==============================================================================
echo   Python Runtime: %VENV_PY%
echo.
echo [1/3] Checking ports 30307 (Offline) and 8080 (Online)...

for %%P in (30307 8080) do (
    for /f "tokens=5" %%a in ('netstat -a -n -o ^| findstr /c:":%%P " ^| findstr "LISTENING"') do (
        if not "%%a"=="0" (
            echo     - Freeing existing process PID %%a on port %%P...
            taskkill /F /PID %%a >nul 2>&1
        )
    )
)

echo [2/3] Starting VectorTrade Offline Engine on port 30307...
start "VectorTrade Offline (localhost:30307)" /D "%~dp0" cmd /k "set PYTHONPATH=%~dp0&& "%VENV_PY%" offline\app.py --host 0.0.0.0 --port 30307"

echo [3/3] Starting VectorTrade Online Server on port 8080...
start "VectorTrade Online (localhost:8080)" /D "%~dp0" cmd /k "set PYTHONPATH=%~dp0&& "%VENV_PY%" -m uvicorn online.app:app --host 0.0.0.0 --port 8080"

ping -n 5 127.0.0.1 >nul

echo.
echo ==============================================================================
echo   BOTH VECTORTRADE APPLICATIONS ARE READY!
echo ==============================================================================
echo.
echo   ^> For OFFLINE App (Global Strategy, 50MA, Pairs, Orders):
echo       Go to: http://localhost:30307
echo       Global: http://localhost:30307/global
echo       50MA:   http://localhost:30307/ma50
echo       Pairs:  http://localhost:30307/pairs
echo       Orders: http://localhost:30307/orders
echo.
echo   ^> For ONLINE App (Execution Plan, Orders, MegaBull):
echo       Go to: http://localhost:8080
echo       Login: http://localhost:8080/login
echo.
echo   Note: Close the two server console windows when you want to stop them.
echo ==============================================================================
echo.
pause
