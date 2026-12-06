@echo off
REM One-time setup for Windows: creates a virtual environment and installs everything.
REM Usage: double-click this file, or run  setup_windows.bat  in Command Prompt.
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    set PYTHON=py -3
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python was not found. Install Python 3.10-3.13 from https://www.python.org/downloads/
        echo and tick "Add python.exe to PATH" during installation.
        pause
        exit /b 1
    )
    set PYTHON=python
)

%PYTHON% --version
%PYTHON% -m venv .venv || goto :error
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :error
pip install -r requirements.txt || goto :error

echo.
echo Setup complete! Start the app by double-clicking run_windows.bat
pause
exit /b 0

:error
echo.
echo Setup failed - see the messages above and the Troubleshooting section in README.md
pause
exit /b 1
