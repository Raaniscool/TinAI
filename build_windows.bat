@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo             Building TinAI.exe
echo ==========================================

where py >nul 2>nul
if errorlevel 1 (
    echo Python launcher "py" was not found.
    echo Install Python 3.10 or newer, then run this file again.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv
    if errorlevel 1 goto :failed
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto :failed
python -m pip install -r requirements.txt
if errorlevel 1 goto :failed
python -m PyInstaller --noconfirm --clean --onefile --name TinAI tinai.py
if errorlevel 1 goto :failed

echo.
echo Build complete: dist\TinAI.exe
echo Copy the EXE to a folder where TinAI can create its data and models folders.
pause
exit /b 0

:failed
echo.
echo Build failed. Read the error above.
pause
exit /b 1
