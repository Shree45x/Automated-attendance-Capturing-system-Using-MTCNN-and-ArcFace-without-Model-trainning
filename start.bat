@echo off
rem One-command launcher for the live demo (Windows).
rem First run creates the "facenv" virtual environment and installs requirements.
setlocal
cd /d "%~dp0"
set "VENV=facenv"
set "PY=%VENV%\Scripts\python.exe"
if not defined PORT set "PORT=5000"

if not exist "%PY%" (
  echo Creating virtual environment "%VENV%" ^(TensorFlow 2.11 needs Python 3.8-3.10^)...
  py -3.10 -m venv "%VENV%" 2>nul || python -m venv "%VENV%"
  if not exist "%PY%" (
    echo Could not create the virtual environment. Install Python 3.10 and try again.
    pause
    exit /b 1
  )
  "%PY%" -m pip install --upgrade pip
  "%PY%" -m pip install -r requirements.txt || (
    echo Installing requirements failed - see the messages above.
    pause
    exit /b 1
  )
)

echo Starting the demo at http://localhost:%PORT%  ^(Ctrl+C to stop^)
"%PY%" demo\app.py --open
if errorlevel 1 pause
