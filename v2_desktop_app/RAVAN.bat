@echo off
rem RAVAN - Realtime Autonomous Vision for Aerial Neutralisation
rem Double-click to launch. Uses absolute paths, so this file can be copied anywhere (e.g. the Desktop).
rem Start-up order:
rem   1. preflight.py scans the serial ports, identifies the Arduino and flashes the RAVAN servo firmware if it is not on it,
rem      then scans the cameras and proves the RAVAN camera delivers frames.
rem   2. the desktop app starts on exactly the port / camera backend that was verified (RAVAN_EXTRA_ARGS).
title RAVAN launcher
set "RAVAN_HOME=E:\RAVAN\RAVAN_App"
set "ELECTRON=%RAVAN_HOME%\desktop\node_modules\electron\dist\electron.exe"
set "PYTHON=E:\RAVAN\RAVAN_PC\.venv_train\Scripts\python.exe"

if not exist "%ELECTRON%" (
  echo RAVAN desktop shell not found: %ELECTRON%
  echo Run "npm install" in %RAVAN_HOME%\desktop first.
  pause
  exit /b 1
)
if not exist "%PYTHON%" (
  echo Python environment not found: %PYTHON%
  pause
  exit /b 1
)

rem Only one RAVAN at a time: a second instance could not open COM3 anyway.
tasklist /FI "IMAGENAME eq electron.exe" 2>nul | find /I "electron.exe" >nul
if not errorlevel 1 (
  echo RAVAN is already running. Press Q in the RAVAN window to quit it first.
  ping -n 5 127.0.0.1 >nul
  exit /b 0
)

cd /d "%RAVAN_HOME%"
"%PYTHON%" "%RAVAN_HOME%\preflight.py"
set "PREFLIGHT=%errorlevel%"
set "RAVAN_EXTRA_ARGS="
if exist "%RAVAN_HOME%\output\preflight_args.txt" set /p RAVAN_EXTRA_ARGS=<"%RAVAN_HOME%\output\preflight_args.txt"

if not "%PREFLIGHT%"=="0" (
  echo.
  echo Preflight found a problem ^(see above^). RAVAN will report the same fault on its start-up screen.
  choice /c LQ /t 30 /d Q /m "Press L to launch RAVAN anyway, Q to quit"
  if errorlevel 2 exit /b 1
)

start "" "%ELECTRON%" "%RAVAN_HOME%\desktop"
exit /b 0
