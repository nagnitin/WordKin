@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.14 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements-windows.lock
if errorlevel 1 goto failed
".venv\Scripts\python.exe" scripts\setup_data.py --full
if errorlevel 1 goto failed
echo Ready. Open Start WordKin.cmd to begin.
pause
exit /b 0
:failed
echo Setup stopped. Read the message above and see README.md.
pause
exit /b 1
