#!/bin/bash

# 2D to 3D Floor Plan Analyzer - Startup Script

echo "=================================="
echo "2D to 3D Floor Plan Analyzer"
echo "=================================="
echo ""

# Check if Python is installed
if ! command -v python &> /dev/null; then
    if ! command -v python3 &> /dev/null; then
        echo "❌ Error: Python is not installed"
        echo "Please install Python 3.6+ and try again"
        exit 1
    fi
    PYTHON_CMD="python3"
else
    PYTHON_CMD="python"
fi

echo "✓ Python found: $PYTHON_CMD"

# Check if weights file exists
if [ ! -f "weights/maskrcnn_15_epochs.h5" ]; then
    echo "⚠️  Warning: Model weights file not found"
    echo "Attempting to download with Git LFS..."
    git lfs pull
fi

# Check if requirements are installed
echo ""
echo "Checking dependencies..."
$PYTHON_CMD -c "import flask, tensorflow, keras" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  Some dependencies are missing"
    echo "Installing base requirements..."
    $PYTHON_CMD -m pip install -r requirements.txt
fi

# Check for optional dependencies
echo ""
echo "Checking optional dependencies..."
$PYTHON_CMD -c "import fitz" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "ℹ️  PyMuPDF not installed (PDF support disabled)"
    echo "   To enable: pip install PyMuPDF"
fi

$PYTHON_CMD -c "import ezdxf" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "ℹ️  ezdxf not installed (CAD support disabled)"
    echo "   To enable: pip install ezdxf"
fi

echo ""
echo "=================================="
echo "Starting Flask Server..."
echo "=================================="
echo ""
echo "Once started, open your browser to:"
echo "  👉 http://localhost:5000"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Run the application
$PYTHON_CMD application.py
