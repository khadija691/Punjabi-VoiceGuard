@echo off
cd /d "%~dp0"
py -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Setup completed. Double-click run.bat.
pause
exit /b 0
:fail
echo Setup failed. Read the error above.
pause
exit /b 1
