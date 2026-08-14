@echo off
title Podcast & Research Paper Agent — Full Stack Launcher
color 0A

echo.
echo ============================================================
echo   PODCAST & RESEARCH PAPER AGENT — STARTING ALL SERVICES
echo ============================================================
echo.

:: ── Pre-flight: free ports if already in use ────────────────────────────────
echo [0/3] Checking and freeing ports 8000, 5173, 8502 ...

for %%P in (8000 5173 8502) do (
    for /f "tokens=5" %%i in ('netstat -ano ^| findstr :%%P ^| findstr LISTENING 2^>nul') do (
        echo       Killing PID %%i on port %%P ...
        taskkill /PID %%i /F >nul 2>&1
    )
)

echo       Ports cleared.
timeout /t 1 /nobreak >nul

:: ── 1. FastAPI Backend (port 8000) ─────────────────────────────────────────
echo.
echo [1/3] Starting FastAPI Backend on http://localhost:8000 ...
start "Backend -- FastAPI :8000" cmd /k "title Backend ^| FastAPI :8000 && cd /d %~dp0 && myenv\Scripts\python run.py"

timeout /t 2 /nobreak >nul

:: ── 2. React Frontend (port 5173) ──────────────────────────────────────────
echo [2/3] Starting React Frontend on http://localhost:5173 ...
start "Frontend -- React :5173" cmd /k "title Frontend ^| React :5173 && cd /d %~dp0\Frontend && npm run dev"

timeout /t 2 /nobreak >nul

:: ── 3. Streamlit Reasoning Monitor (port 8502) ─────────────────────────────
echo [3/3] Starting Streamlit Reasoning Monitor on http://localhost:8502 ...
start "Monitor -- Streamlit :8502" cmd /k "title Monitor ^| Streamlit :8502 && cd /d %~dp0 && myenv\Scripts\streamlit run streamlit_app.py --server.port 8502 --server.headless true"

echo.
echo ============================================================
echo   ALL SERVICES LAUNCHED IN SEPARATE WINDOWS
echo.
echo   Backend API       -^>  http://localhost:8000
echo   API Docs          -^>  http://localhost:8000/docs
echo   React Frontend    -^>  http://localhost:5173
echo   Reasoning Monitor -^>  http://localhost:8502
echo ============================================================
echo.
echo   Press any key to open all URLs in your browser...
pause >nul

start "" "http://localhost:5173"
timeout /t 1 /nobreak >nul
start "" "http://localhost:8502"
timeout /t 1 /nobreak >nul
start "" "http://localhost:8000/docs"
