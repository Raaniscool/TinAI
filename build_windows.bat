@echo off
setlocal
cd /d "%~dp0"

title Build TinAI Windows Desktop App
echo ==========================================
echo       Building TinAI Desktop App
echo ==========================================
echo.
echo This creates a normal Windows GUI program.
echo TinAI.exe opens in its own window, not a terminal.
echo.

where py >nul 2>nul
if errorlevel 1 (
    echo Python 3.10 or newer was not found.
    echo Install Python, then double-click this file again.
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
python -m unittest -v
if errorlevel 1 goto :failed
python train.py --pretrained
if errorlevel 1 goto :failed
python -m PyInstaller --noconfirm --clean --onefile --windowed --name TinAI --add-data "corpora.json;." --add-data "models/tinai_model.json;models" tinai_gui.py
if errorlevel 1 goto :failed

echo.
echo ==========================================
echo Build complete!
echo Your app is: dist\TinAI.exe
echo Double-click TinAI.exe to open the program.
echo ==========================================
pause
exit /b 0

:failed
echo.
echo Build failed. Read the error above.
pause
exit /b 1
