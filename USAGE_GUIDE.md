# 2D to 3D Floor Plan Analyzer - Usage Guide

## Overview
This application uses Mask R-CNN deep learning to detect walls, windows, and doors from 2D floor plan files. It now supports multiple file formats including images, PDFs, and CAD files.

## Supported File Formats

### 🖼️ Image Files (Always Supported)
- JPG/JPEG
- PNG
- GIF
- BMP
- WebP
- TIFF

### 📕 PDF Files (Optional)
- PDF floor plan documents
- First page is automatically converted to image
- Requires: `PyMuPDF` library

### 📐 CAD Files (Optional)
- DXF files (AutoCAD Drawing Exchange Format)
- DWG files (requires conversion to DXF first)
- Requires: `ezdxf` library

## Installation

### 1. Install Base Requirements
```bash
pip install -r requirements.txt
```

### 2. Install Extended Format Support (Optional)
For PDF and CAD file support:
```bash
pip install -r requirements-extended.txt
```

Or install individually:
```bash
# For PDF support
pip install PyMuPDF

# For CAD (DXF) support
pip install ezdxf
```

## Running the Application

### Start the Backend Server
```bash
python application.py
```
The server will start on `http://0.0.0.0:5000`

### Access the Frontend
Open one of the following in your web browser:

1. **New Enhanced UI**: `upload.html`
   - Modern, responsive design
   - Drag & drop file upload
   - Real-time statistics
   - Better visualization

2. **Original UI**: `index.html`
   - Simple, lightweight interface
   - Image-only preview

## Using the Application

### Method 1: Web Interface (Recommended)

1. Open `upload.html` in your browser
2. Upload a floor plan file by:
   - Clicking the upload area and selecting a file
   - Dragging and dropping a file
3. Click "Analyze Floor Plan"
4. View the results:
   - Detected elements highlighted with colored bounding boxes
   - Statistics showing count of walls, windows, doors
   - JSON data with coordinates

### Method 2: API Endpoint

#### Upload and Analyze
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -F "image=@/path/to/floorplan.png"
```

#### Check Server Status
```bash
curl http://127.0.0.1:5000/status
```

Response:
```json
{
  "status": "running",
  "supported_formats": {
    "images": ["jpg", "jpeg", "png", "gif", "bmp", "webp", "tiff"],
    "pdf": true,
    "cad": true
  },
  "message": "Upload images, PDFs, or DXF files for floor plan analysis"
}
```

### Method 3: Command Line (Standalone)
```bash
python infer.py --image /path/to/floorplan.png --output results.json
```

## API Response Format

```json
{
  "points": [
    {
      "x1": 100,
      "y1": 150,
      "x2": 200,
      "y2": 250
    }
  ],
  "classes": [
    {
      "name": "wall"
    }
  ],
  "Width": 1024,
  "Height": 768,
  "averageDoor": 85.5
}
```

### Response Fields:
- **points**: Array of bounding boxes (x1, y1, x2, y2 coordinates)
- **classes**: Corresponding class names for each detection
  - `wall` - Interior/exterior walls (Coral color)
  - `window` - Windows (Blue color)
  - `door` - Doors (Yellow color)
- **Width**: Original image width
- **Height**: Original image height
- **averageDoor**: Average door dimension (used for scaling)

## File Type Handling

### Images
Directly processed by the Mask R-CNN model.

### PDFs
1. First page is extracted
2. Converted to high-resolution image (2x zoom)
3. Processed like a regular image

### CAD Files (DXF)
1. DXF is rendered using matplotlib
2. Converted to PNG image
3. Processed by the model

**Note**: DWG files are not directly supported. Convert them to DXF format first using AutoCAD or free tools like DWG TrueView.

## Tips for Best Results

1. **Use Clear Floor Plans**: Hand-drawn or professionally created floor plans work best
2. **High Resolution**: Higher resolution images provide better detection accuracy
3. **PDF Quality**: Ensure PDFs are vector-based or high-resolution raster images
4. **CAD Files**: DXF files should have clear line work; complex 3D models may not work well

## Troubleshooting

### PDF Support Not Working
```
Error: PDF support not available
```
**Solution**: Install PyMuPDF
```bash
pip install PyMuPDF
```

### CAD Support Not Working
```
Error: CAD support not available
```
**Solution**: Install ezdxf
```bash
pip install ezdxf
```

### Model Not Loading
```
Error: Cannot load weights file
```
**Solution**: Ensure `weights/maskrcnn_15_epochs.h5` exists. If using Git LFS, run:
```bash
git lfs pull
```

### Port Already in Use
```
Error: Address already in use
```
**Solution**: Change the port in `application.py`:
```python
application.run(host='0.0.0.0', port=5001)  # Use a different port
```

## Architecture

```
User uploads file (image/PDF/CAD)
         ↓
Flask backend receives file
         ↓
File type detection (by extension)
         ↓
Convert to PIL Image:
  - Image: Direct conversion
  - PDF: First page → image
  - CAD: Render → image
         ↓
Preprocess image for Mask R-CNN
         ↓
Run inference (detect walls, windows, doors)
         ↓
Extract bounding boxes & classes
         ↓
Return JSON response
         ↓
Frontend displays results with colored overlays
```

## Model Information

- **Architecture**: Mask R-CNN with ResNet101 backbone
- **Classes**: Background, Wall, Window, Door (4 total)
- **Training Dataset**: Cubicasa5K (5,000 floor plans)
- **Training Duration**: ~40 hours (15 epochs)
- **Transfer Learning**: Initialized with MS COCO weights

## Credits

This project uses:
- Matterport Mask R-CNN implementation
- TensorFlow & Keras for deep learning
- PyMuPDF for PDF processing
- ezdxf for CAD file support
- Flask for the web server

## License

See the main repository for license information.
