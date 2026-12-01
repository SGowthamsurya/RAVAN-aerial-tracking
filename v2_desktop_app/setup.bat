@echo off
rem RAVAN first-time setup. Run this ONCE after unzipping, on this PC, before RAVAN.bat.
rem Creates a local Python virtual environment (.venv) next to this file and installs everything RAVAN needs.
rem Works with or without an NVIDIA GPU: GPU/CPU is decided automatically at launch time by RAVAN.bat.
setlocal
cd /d "%~dp0"
title RAVAN setup

where py >nul 2>nul
if errorlevel 1 (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python was not found on this PC.
    echo Install Python 3.10, 3.11 or 3.12 from https://python.org/downloads ^(check "Add to PATH" during install^), then run this again.
    pause
    exit /b 1
  )
  set "PY=python"
) else (
  set "PY=py -3"
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating the Python environment ^(.venv^) ...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo Failed to create .venv. See the error above.
    pause
    exit /b 1
  )
)

echo Removing any previously installed torch/torchvision build (so a wrong one, e.g. CPU-only, never lingers) ...
".venv\Scripts\python.exe" -m pip uninstall -y torch torchvision >nul 2>nul

echo Installing RAVAN's Python packages ^(leaves already-correct packages alone, this can take a few minutes^) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements-cpu.txt
if errorlevel 1 (
  echo.
  echo Package install failed. See the error above and re-run setup.bat after fixing it.
  pause
  exit /b 1
)

if exist "desktop\package.json" (
  where npm >nul 2>nul
  if not errorlevel 1 (
    if not exist "desktop\node_modules\electron" (
      echo Installing the desktop app shell ^(Electron^) ...
      pushd desktop
      call npm install
      popd
    )
  )
)

echo.
echo Setup complete. Plug in the Arduino and the camera, then run RAVAN.bat.
pause
