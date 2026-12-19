@echo off
rem SYNERA AI: double-click to install and run (Windows). Needs Python 3.10+ from python.org ("Add to PATH" ticked).
cd /d "%~dp0"
if not exist .venv (
  echo Creating a private Python environment ...
  py -3 -m venv .venv || python -m venv .venv
)
call .venv\Scripts\activate.bat
echo Installing packages (first time only, a few minutes) ...
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt
echo.
echo Starting SYNERA. The first start may spend about 3 minutes rebuilding the AI models for your scikit-learn version.
echo When you see "SYNERA is running", the browser opens by itself.
start "" cmd /c "timeout /t 12 >nul & start http://localhost:5000/synera"
python backend.py
pause
