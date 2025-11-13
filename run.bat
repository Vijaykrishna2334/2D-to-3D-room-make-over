@echo off
REM 2D to 3D Floor Plan Analyzer - Startup Script for Windows

echo ==================================
echo 2D to 3D Floor Plan Analyzer
echo ==================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed
    echo Please install Python 3.6+ and try again
    pause
    exit /b 1
)

echo [OK] Python found
echo.

REM Check if weights file exists
if not exist "weights\maskrcnn_15_epochs.h5" (
    echo Warning: Model weights file not found
    echo Attempting to download with Git LFS...
    git lfs pull
)

REM Check if requirements are installed
echo Checking dependencies...
python -c "import flask, tensorflow, keras" >nul 2>&1
if %errorlevel% neq 0 (
    echo Warning: Some dependencies are missing
    echo Installing base requirements...
    python -m pip install -r requirements.txt
)

REM Check for optional dependencies
echo.
echo Checking optional dependencies...
python -c "import fitz" >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] PyMuPDF not installed ^(PDF support disabled^)
    echo        To enable: pip install PyMuPDF
)

python -c "import ezdxf" >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] ezdxf not installed ^(CAD support disabled^)
    echo        To enable: pip install ezdxf
)

echo.
echo ==================================
echo Starting Flask Server...
echo ==================================
echo.
echo Once started, open your browser to:
echo   http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo.

REM Run the application
python application.py

pause
