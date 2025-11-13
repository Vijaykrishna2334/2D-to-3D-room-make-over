# 🚀 Quick Start Guide - 2D to 3D Floor Plan Analyzer

## What This Does
Analyzes floor plans using AI to automatically detect **walls**, **windows**, and **doors** from:
- 📷 **Image files** (JPG, PNG, GIF, BMP, WebP, TIFF)
- 📕 **PDF files** (first page)
- 📐 **CAD files** (DXF format)

## How to Run (3 Simple Steps)

### Step 1: Install Dependencies
```bash
# Install base requirements
pip install -r requirements.txt

# Optional: For PDF and CAD support
pip install -r requirements-extended.txt
```

### Step 2: Start the Application
```bash
python application.py
```

You'll see:
```
Starting Flask server...
Loading Mask R-CNN model from: ./weights/maskrcnn_15_epochs.h5
Model loaded successfully.
 * Running on http://0.0.0.0:5000
```

### Step 3: Open in Browser
Open your web browser and go to:
```
http://localhost:5000
```

## Using the Application

1. **Upload a File**
   - Click the upload area or drag & drop your floor plan
   - Supports: Images, PDFs, or DXF files

2. **Click "Analyze Floor Plan"**
   - Wait for AI processing (takes a few seconds)

3. **View Results**
   - See detected walls (🟠 coral), windows (🔵 blue), and doors (🟡 yellow)
   - Get count statistics
   - Download JSON data with coordinates

## Example Files
Try the demo file in `assets/demo_1.png` to test the system!

## Troubleshooting

### Model File Missing
```
Error: Cannot load weights file
```
**Fix**: Make sure you have Git LFS installed and run:
```bash
git lfs pull
```

### Port Already in Use
```
Error: Address already in use
```
**Fix**: Either close other applications using port 5000, or edit `application.py` line 353 to use a different port:
```python
application.run(host='0.0.0.0', port=5001)
```

### PDF Support Not Working
```
Warning: PyMuPDF not installed. PDF support disabled.
```
**Fix**: Install PyMuPDF:
```bash
pip install PyMuPDF
```

### CAD Support Not Working
```
Warning: ezdxf not installed. CAD support disabled.
```
**Fix**: Install ezdxf:
```bash
pip install ezdxf
```

## System Requirements
- **Python**: 3.6+
- **RAM**: 4GB minimum (8GB recommended)
- **GPU**: Optional (runs on CPU, faster with NVIDIA GPU)
- **Storage**: ~2GB for model weights

## What Gets Detected
- **Walls** 🟠 - Interior and exterior walls
- **Windows** 🔵 - All window openings
- **Doors** 🟡 - Door openings and frames

## API Usage
You can also use the API directly:

```bash
# Upload and analyze
curl -X POST http://localhost:5000/predict \
  -F "image=@/path/to/floorplan.png"

# Check status
curl http://localhost:5000/status
```

## Need More Help?
See the full documentation in `USAGE_GUIDE.md`

---
**Built with**: TensorFlow, Keras, Mask R-CNN, Flask
