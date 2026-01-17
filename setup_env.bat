@echo off
echo ==========================================
echo   Setting up Emotion Project Environment
echo ==========================================

:: 1. check python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not found! Please install Python 3.10+ first.
    pause
    exit /b
)

:: 2. Create venv if missing
if not exist ".venv" (
    echo [INFO] Creating virtual environment (.venv)...
    python -m venv .venv
) else (
    echo [INFO] Virtual environment already exists.
)

:: 3. Activate and Install
echo [INFO] Installing dependencies...
call .venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib
:: Install PyTorch with CUDA 12.4 support
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu124

echo.
echo ==========================================
echo           SETUP COMPLETE!
echo ==========================================
echo.
echo You can now run the project with:
echo    .venv\Scripts\python.exe main.py
echo.
pause
