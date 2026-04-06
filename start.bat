@echo off
REM CFM-WG Neural Network Weight Generation System
REM Version: 1.0.0

title CFM-WG System

echo ==============================================
echo   CFM-WG Neural Network Weight Generation
echo   Version 1.0.0
echo ==============================================
echo.

if "%1"=="install" goto install
if "%1"=="backend" goto backend
if "%1"=="frontend" goto frontend
if "%1"=="start" goto start
if "%1"=="" goto start
goto help

:install
echo [Installing Dependencies]
echo.
echo Installing backend dependencies...
cd backend
pip install -r requirements.txt
cd ..
echo.
echo Installing frontend dependencies...
cd frontend
call npm install
cd ..
echo.
echo Installation Complete!
pause
goto end

:backend
echo [Starting Backend Service]
cd backend
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
goto end

:frontend
echo [Starting Frontend Service]
cd frontend
call npm start
goto end

:start
echo [Starting System]
echo.
start "Backend" cmd /c "cd /d %~dp0backend && python -m uvicorn app:app --host 0.0.0.0 --port 8000"
echo Backend started: http://localhost:8000
timeout /t 5 /nobreak > nul
start "Frontend" cmd /c "cd /d %~dp0frontend && npm start"
echo Frontend started: http://localhost:3000
echo.
echo System Started!
echo Frontend: http://localhost:3000
echo Backend:  http://localhost:8000
echo API Docs: http://localhost:8000/docs
echo.
pause
goto end

:help
echo Usage: start.bat [command]
echo   install  - Install dependencies
echo   start    - Start system
echo   backend  - Start backend only
echo   frontend - Start frontend only
pause
goto end

:end
