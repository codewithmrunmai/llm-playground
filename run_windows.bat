@echo off
REM Starts the Tiny LLM Playground on Windows. Opens http://localhost:8501 in your browser.
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
    echo Virtual environment not found - run setup_windows.bat first.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
streamlit run app.py
pause
