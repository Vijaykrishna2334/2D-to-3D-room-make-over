# import os
# import PIL
# import numpy


# from numpy.lib.function_base import average


# from numpy import zeros
# from numpy import asarray

# from mrcnn.config import Config

# from mrcnn.model import MaskRCNN

# from skimage.draw import polygon2mask
# from skimage.io import imread

# from datetime import datetime


# from io import BytesIO
# from mrcnn.utils import extract_bboxes
# from numpy import expand_dims
# from matplotlib import pyplot
# from matplotlib.patches import Rectangle
# from keras.backend import clear_session
# import json
# from flask import Flask, flash, request,jsonify, redirect, url_for
# from werkzeug.utils import secure_filename

# from skimage.io import imread
# from mrcnn.model import mold_image

# import tensorflow as tf
# import sys

# from PIL import Image


# global _model
# global _graph
# global cfg
# ROOT_DIR = os.path.abspath("./")
# WEIGHTS_FOLDER = "./weights"

# from flask_cors import CORS, cross_origin

# sys.path.append(ROOT_DIR)

# MODEL_NAME = "mask_rcnn_hq"
# WEIGHTS_FILE_NAME = 'maskrcnn_15_epochs.h5'

# application=Flask(__name__)
# cors = CORS(application, resources={r"/*": {"origins": "*"}})


# class PredictionConfig(Config):
# 	# define the name of the configuration
# 	NAME = "floorPlan_cfg"
# 	# number of classes (background + door + wall + window)
# 	NUM_CLASSES = 1 + 3
# 	# simplify GPU config
# 	GPU_COUNT = 1
# 	IMAGES_PER_GPU = 1

# @application.before_first_request
# def load_model():
# 	global cfg
# 	global _model
# 	model_folder_path = os.path.abspath("./") + "/mrcnn"
# 	weights_path= os.path.join(WEIGHTS_FOLDER, WEIGHTS_FILE_NAME)
# 	cfg=PredictionConfig()
# 	print(cfg.IMAGE_RESIZE_MODE)
# 	print('==============before loading model=========')
# 	_model = MaskRCNN(mode='inference', model_dir=model_folder_path,config=cfg)
# 	print('=================after loading model==============')
# 	_model.load_weights(weights_path, by_name=True)
# 	global _graph
# 	_graph = tf.get_default_graph()


# def myImageLoader(imageInput):
# 	image =  numpy.asarray(imageInput)


# 	h,w,c=image.shape
# 	if image.ndim != 3:
# 		image = skimage.color.gray2rgb(image)
# 		if image.shape[-1] == 4:
# 			image = image[..., :3]
# 	return image,w,h

# def getClassNames(classIds):
# 	result=list()
# 	for classid in classIds:
# 		data={}
# 		if classid==1:
# 			data['name']='wall'
# 		if classid==2:
# 			data['name']='window'
# 		if classid==3:
# 			data['name']='door'
# 		result.append(data)

# 	return result
# def normalizePoints(bbx,classNames):
# 	normalizingX=1
# 	normalizingY=1
# 	result=list()
# 	doorCount=0
# 	index=-1
# 	doorDifference=0
# 	for bb in bbx:
# 		index=index+1
# 		if(classNames[index]==3):
# 			doorCount=doorCount+1
# 			if(abs(bb[3]-bb[1])>abs(bb[2]-bb[0])):
# 				doorDifference=doorDifference+abs(bb[3]-bb[1])
# 			else:
# 				doorDifference=doorDifference+abs(bb[2]-bb[0])


# 		result.append([bb[0]*normalizingY,bb[1]*normalizingX,bb[2]*normalizingY,bb[3]*normalizingX])
# 	return result,(doorDifference/doorCount)


# def turnSubArraysToJson(objectsArr):
# 	result=list()
# 	for obj in objectsArr:
# 		data={}
# 		data['x1']=obj[1]
# 		data['y1']=obj[0]
# 		data['x2']=obj[3]
# 		data['y2']=obj[2]
# 		result.append(data)
# 	return result


# @application.route('/',methods=['GET', 'POST'])
# def prediction():

# 	if request.method == "GET":
# 		return """
# 			<h1>Mask R-CNN Floorplan Predictor</h1>
# 			<p>Send a <code>POST</code> to this URL with a form-file named <code>image</code>.</p>
# 			<form method="post" enctype="multipart/form-data">
# 				<input type="file" name="image" accept="image/*">
# 				<button type="submit">Upload + Predict</button>
# 			</form>
# 		""", 200

# 	global cfg
# 	imagefile = PIL.Image.open(request.files['image'].stream)
# 	image,w,h=myImageLoader(imagefile)
# 	print(h,w)
# 	scaled_image = mold_image(image, cfg)
# 	sample = expand_dims(scaled_image, 0)

# 	global _model
# 	global _graph
# 	with _graph.as_default():
# 		r = _model.detect(sample, verbose=0)[0]

# 	#output_data = model_api(imagefile)

# 	data={}
# 	bbx=r['rois'].tolist()
# 	temp,averageDoor=normalizePoints(bbx,r['class_ids'])
# 	temp=turnSubArraysToJson(temp)
# 	data['points']=temp
# 	data['classes']=getClassNames(r['class_ids'])
# 	data['Width']=w
# 	data['Height']=h
# 	data['averageDoor']=averageDoor
# 	return jsonify(data)


# if __name__ =='__main__':
# 	application.debug=True
# 	print('===========before running==========')
# 	application.run()
# 	print('===========after running==========')


import os
import sys
import numpy as np
from io import BytesIO
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import tensorflow as tf
import json

from mrcnn.config import Config
from mrcnn.model import MaskRCNN
from mrcnn.utils import extract_bboxes
from mrcnn.model import mold_image
from numpy import expand_dims

# Optional imports for PDF and CAD support
try:
    import fitz  # PyMuPDF
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    print("Warning: PyMuPDF not installed. PDF support disabled.")

try:
    import ezdxf
    from ezdxf.addons.drawing import RenderContext, Frontend
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
    import matplotlib.pyplot as plt
    CAD_SUPPORT = True
except ImportError:
    CAD_SUPPORT = False
    print("Warning: ezdxf not installed. CAD support disabled.")

# ============================
# Configuration
# ============================
WEIGHTS_FOLDER = "./weights"
WEIGHTS_FILE_NAME = 'maskrcnn_15_epochs.h5'


class PredictionConfig(Config):
    NAME = "floorPlan_cfg"
    NUM_CLASSES = 1 + 3  # background + wall, window, door
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1


# ============================
# Flask App Setup
# ============================
application = Flask(__name__)
CORS(application, resources={r"/*": {"origins": "*"}})

global_model = None
config = None


@application.before_request
def load_model():
    if hasattr(application, '_is_model_loaded') and application._is_model_loaded:
        return
    application._is_model_loaded = True
    global global_model, config
    config = PredictionConfig()
    model_dir = os.path.abspath("./mrcnn")
    weights_path = os.path.join(WEIGHTS_FOLDER, WEIGHTS_FILE_NAME)
    print("Loading Mask R-CNN model from:", weights_path)
    global_model = MaskRCNN(mode='inference', model_dir=model_dir, config=config)
    global_model.load_weights(weights_path, by_name=True)
    print("Model loaded successfully.")


# ============================
# Helper Functions
# ============================

def myImageLoader(image_input):
    image = image_input.convert('RGB')
    image = np.asarray(image)
    h, w = image.shape[:2]
    return image, w, h


def getClassNames(class_ids):
    mapping = {1: 'wall', 2: 'window', 3: 'door'}
    return [{'name': mapping.get(cid, 'unknown')} for cid in class_ids]


def normalizePoints(bboxes, class_ids):
    result = []
    door_diff_sum = 0
    door_count = 0
    for idx, bb in enumerate(bboxes):
        cid = class_ids[idx]
        x1, y1, x2, y2 = bb
        result.append([y1, x1, y2, x2])
        # accumulate door size for average
        if cid == 3:
            door_count += 1
            width = abs(x2 - x1)
            height = abs(y2 - y1)
            door_diff_sum += max(width, height)
    avg_door = (door_diff_sum / door_count) if door_count else 0
    return result, avg_door


def turnSubArraysToJson(arrays):
    return [{'x1': a[1], 'y1': a[0], 'x2': a[3], 'y2': a[2]} for a in arrays]


def pdf_to_image(pdf_stream):
    """
    Convert first page of PDF to PIL Image
    """
    if not PDF_SUPPORT:
        raise ValueError("PDF support not available. Install PyMuPDF: pip install PyMuPDF")

    # Read PDF from stream
    pdf_bytes = pdf_stream.read()
    pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")

    # Get first page
    page = pdf_document[0]

    # Render page to image with high DPI for better quality
    zoom = 2.0  # Increase resolution
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)

    # Convert to PIL Image
    img_data = pix.tobytes("png")
    image = Image.open(BytesIO(img_data))

    pdf_document.close()
    return image


def dxf_to_image(dxf_stream):
    """
    Convert DXF file to PIL Image
    """
    if not CAD_SUPPORT:
        raise ValueError("CAD support not available. Install ezdxf: pip install ezdxf")

    # Save stream to temporary file (ezdxf requires file path)
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix='.dxf') as tmp_file:
        tmp_path = tmp_file.name
        tmp_file.write(dxf_stream.read())

    try:
        # Read DXF file
        doc = ezdxf.readfile(tmp_path)
        msp = doc.modelspace()

        # Setup matplotlib backend
        fig = plt.figure(figsize=(12, 12), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ctx = RenderContext(doc)
        out = MatplotlibBackend(ax)

        # Render DXF
        Frontend(ctx, out).draw_layout(msp, finalize=True)

        # Convert matplotlib figure to PIL Image
        buf = BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        image = Image.open(buf)
        plt.close(fig)

        return image
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def get_file_type(filename):
    """
    Determine file type from filename
    """
    ext = filename.lower().split('.')[-1]
    if ext in ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'tiff']:
        return 'image'
    elif ext == 'pdf':
        return 'pdf'
    elif ext in ['dxf', 'dwg']:
        return 'cad'
    else:
        return 'unknown'


def convert_to_image(file_storage):
    """
    Convert uploaded file to PIL Image based on file type
    """
    filename = file_storage.filename
    file_type = get_file_type(filename)

    if file_type == 'image':
        # Direct image file
        return Image.open(file_storage.stream).convert('RGB')

    elif file_type == 'pdf':
        # PDF file - convert first page to image
        return pdf_to_image(file_storage.stream).convert('RGB')

    elif file_type == 'cad':
        # CAD file (DXF)
        if filename.lower().endswith('.dwg'):
            raise ValueError("DWG files not directly supported. Please convert to DXF format first.")
        return dxf_to_image(file_storage.stream).convert('RGB')

    else:
        raise ValueError(f"Unsupported file type: {filename}")


# ============================
# Routes
# ============================
@application.route('/predict', methods=['POST'])
def prediction():
    if request.method == 'GET':
        # simple upload form
        return (
            """
            <h1>Mask R-CNN Floorplan Predictor</h1>
            <p>Upload an image to get wall, window, and door detections.</p>
            <form method="post" enctype="multipart/form-data">
              <input type="file" name="image" accept="image/*" required>
              <button type="submit">Upload + Predict</button>
            </form>
            """, 200
        )

    # POST: perform prediction
    if 'image' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['image']

    try:
        # Convert file to image (supports images, PDFs, and CAD files)
        pil_img = convert_to_image(file)
        image, w, h = myImageLoader(pil_img)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'File processing error: {str(e)}'}), 500
    molded = mold_image(image, config)
    sample = expand_dims(molded, 0)

    r = global_model.detect(sample, verbose=0)[0]

    bboxes = r['rois'].tolist()
    norm_boxes, avg_door = normalizePoints(bboxes, r['class_ids'])
    json_boxes = turnSubArraysToJson(norm_boxes)

    response = {
        'points': json_boxes,
        'classes': getClassNames(r['class_ids']),
        'Width': w,
        'Height': h,
        'averageDoor': avg_door
    }

    # Save to file
    with open('disney_1.json', 'w') as f:
        json.dump(response, f, indent=4)

    return jsonify(response)


@application.route('/', methods=['GET'])
def index():
    """Serve the main frontend application"""
    return '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>2D to 3D Floor Plan Analyzer</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 2rem;
        }

        .container {
            max-width: 1400px;
            margin: 0 auto;
        }

        .header {
            text-align: center;
            color: white;
            margin-bottom: 2rem;
        }

        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }

        .header p {
            font-size: 1.1rem;
            opacity: 0.9;
        }

        .main-content {
            display: grid;
            grid-template-columns: 1fr 2fr;
            gap: 2rem;
            margin-top: 2rem;
        }

        .card {
            background: white;
            border-radius: 12px;
            padding: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }

        .upload-section h2 {
            color: #333;
            margin-bottom: 1.5rem;
            font-size: 1.5rem;
        }

        .file-upload-area {
            border: 3px dashed #667eea;
            border-radius: 8px;
            padding: 2rem;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            background: #f8f9ff;
        }

        .file-upload-area:hover {
            border-color: #764ba2;
            background: #f0f1ff;
        }

        .file-upload-area.drag-over {
            border-color: #764ba2;
            background: #e8e9ff;
        }

        .upload-icon {
            font-size: 3rem;
            margin-bottom: 1rem;
        }

        .file-types {
            margin-top: 1rem;
            font-size: 0.9rem;
            color: #666;
        }

        .file-type-badge {
            display: inline-block;
            background: #667eea;
            color: white;
            padding: 0.3rem 0.8rem;
            border-radius: 20px;
            margin: 0.2rem;
            font-size: 0.85rem;
        }

        #file-input {
            display: none;
        }

        .selected-file {
            margin-top: 1.5rem;
            padding: 1rem;
            background: #f0f1ff;
            border-radius: 8px;
            display: none;
        }

        .selected-file.active {
            display: block;
        }

        .file-info {
            display: flex;
            align-items: center;
            gap: 1rem;
        }

        .file-icon {
            font-size: 2rem;
        }

        .file-details h4 {
            color: #333;
            margin-bottom: 0.3rem;
        }

        .file-details p {
            color: #666;
            font-size: 0.9rem;
        }

        .action-buttons {
            margin-top: 1.5rem;
            display: flex;
            gap: 1rem;
        }

        button {
            flex: 1;
            padding: 1rem;
            border: none;
            border-radius: 8px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
        }

        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }

        .btn-primary:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }

        .btn-primary:disabled {
            background: #ccc;
            cursor: not-allowed;
            transform: none;
        }

        .btn-secondary {
            background: #f0f1ff;
            color: #667eea;
        }

        .btn-secondary:hover {
            background: #e8e9ff;
        }

        .loader {
            display: none;
            margin: 1rem auto;
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
        }

        .loader.active {
            display: block;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .results-section h2 {
            color: #333;
            margin-bottom: 1.5rem;
            font-size: 1.5rem;
        }

        .preview-container {
            position: relative;
            background: #f8f9fa;
            border-radius: 8px;
            overflow: hidden;
            min-height: 400px;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .preview-placeholder {
            text-align: center;
            color: #999;
            padding: 2rem;
        }

        .preview-placeholder-icon {
            font-size: 4rem;
            margin-bottom: 1rem;
        }

        #image-container {
            position: relative;
            width: 100%;
            display: none;
        }

        #image-container.active {
            display: block;
        }

        #preview {
            max-width: 100%;
            height: auto;
            display: block;
            border-radius: 8px;
        }

        #canvas {
            position: absolute;
            top: 0;
            left: 0;
            pointer-events: none;
        }

        .detection-stats {
            margin-top: 1.5rem;
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1rem;
        }

        .stat-card {
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            padding: 1rem;
            border-radius: 8px;
            text-align: center;
        }

        .stat-value {
            font-size: 2rem;
            font-weight: bold;
            margin-bottom: 0.3rem;
        }

        .stat-value.walls { color: #ee6c4d; }
        .stat-value.windows { color: #06a3d5; }
        .stat-value.doors { color: #ffcb05; }

        .stat-label {
            color: #666;
            font-size: 0.9rem;
        }

        .json-output {
            margin-top: 1.5rem;
        }

        .json-output h3 {
            color: #333;
            margin-bottom: 1rem;
            font-size: 1.2rem;
        }

        #json-display {
            background: #2d3748;
            color: #e2e8f0;
            padding: 1.5rem;
            border-radius: 8px;
            font-family: 'Courier New', Courier, monospace;
            font-size: 0.85rem;
            max-height: 400px;
            overflow-y: auto;
            white-space: pre-wrap;
        }

        .legend {
            margin-top: 1rem;
            display: flex;
            gap: 1.5rem;
            flex-wrap: wrap;
        }

        .legend-item {
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .legend-color {
            width: 20px;
            height: 20px;
            border-radius: 4px;
        }

        .color-wall { background: rgba(238, 108, 77, 0.7); }
        .color-window { background: rgba(6, 163, 213, 0.7); }
        .color-door { background: rgba(255, 203, 5, 0.7); }

        .error-message {
            background: #fee;
            color: #c33;
            padding: 1rem;
            border-radius: 8px;
            margin-top: 1rem;
            display: none;
        }

        .error-message.active {
            display: block;
        }

        @media (max-width: 968px) {
            .main-content {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏗️ 2D to 3D Floor Plan Analyzer</h1>
            <p>Upload floor plans in multiple formats - Images, CAD files, or PDFs</p>
        </div>

        <div class="main-content">
            <!-- Upload Section -->
            <div class="card upload-section">
                <h2>Upload Floor Plan</h2>

                <div class="file-upload-area" id="drop-zone">
                    <div class="upload-icon">📁</div>
                    <h3>Drag & Drop or Click to Upload</h3>
                    <p>Upload your floor plan file</p>
                    <div class="file-types">
                        <span class="file-type-badge">JPG</span>
                        <span class="file-type-badge">PNG</span>
                        <span class="file-type-badge">PDF</span>
                        <span class="file-type-badge">DXF</span>
                    </div>
                </div>

                <input type="file" id="file-input" accept="image/*,.pdf,.dxf,.dwg">

                <div class="selected-file" id="selected-file">
                    <div class="file-info">
                        <div class="file-icon" id="file-icon">📄</div>
                        <div class="file-details">
                            <h4 id="file-name">No file selected</h4>
                            <p id="file-size">0 KB</p>
                        </div>
                    </div>
                </div>

                <div class="action-buttons">
                    <button class="btn-primary" id="analyze-btn" disabled>
                        🔍 Analyze Floor Plan
                    </button>
                    <button class="btn-secondary" id="clear-btn">
                        🗑️ Clear
                    </button>
                </div>

                <div class="loader" id="loader"></div>

                <div class="error-message" id="error-message"></div>
            </div>

            <!-- Results Section -->
            <div class="card results-section">
                <h2>Analysis Results</h2>

                <div class="preview-container">
                    <div class="preview-placeholder" id="placeholder">
                        <div class="preview-placeholder-icon">🖼️</div>
                        <p>Your floor plan preview will appear here</p>
                    </div>

                    <div id="image-container">
                        <img id="preview" alt="Floor plan preview">
                        <canvas id="canvas"></canvas>
                    </div>
                </div>

                <div class="legend">
                    <div class="legend-item">
                        <div class="legend-color color-wall"></div>
                        <span>Walls</span>
                    </div>
                    <div class="legend-item">
                        <div class="legend-color color-window"></div>
                        <span>Windows</span>
                    </div>
                    <div class="legend-item">
                        <div class="legend-color color-door"></div>
                        <span>Doors</span>
                    </div>
                </div>

                <div class="detection-stats" id="stats" style="display: none;">
                    <div class="stat-card">
                        <div class="stat-value walls" id="wall-count">0</div>
                        <div class="stat-label">Walls</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value windows" id="window-count">0</div>
                        <div class="stat-label">Windows</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value doors" id="door-count">0</div>
                        <div class="stat-label">Doors</div>
                    </div>
                </div>

                <div class="json-output">
                    <h3>Detection Data (JSON)</h3>
                    <div id="json-display">No results yet. Upload and analyze a floor plan to see detection data.</div>
                </div>
            </div>
        </div>
    </div>

    <script>
        // DOM Elements
        const dropZone = document.getElementById('drop-zone');
        const fileInput = document.getElementById('file-input');
        const selectedFileDiv = document.getElementById('selected-file');
        const fileIcon = document.getElementById('file-icon');
        const fileName = document.getElementById('file-name');
        const fileSize = document.getElementById('file-size');
        const analyzeBtn = document.getElementById('analyze-btn');
        const clearBtn = document.getElementById('clear-btn');
        const loader = document.getElementById('loader');
        const errorMessage = document.getElementById('error-message');
        const placeholder = document.getElementById('placeholder');
        const imageContainer = document.getElementById('image-container');
        const preview = document.getElementById('preview');
        const canvas = document.getElementById('canvas');
        const jsonDisplay = document.getElementById('json-display');
        const stats = document.getElementById('stats');
        const wallCount = document.getElementById('wall-count');
        const windowCount = document.getElementById('window-count');
        const doorCount = document.getElementById('door-count');

        const ctx = canvas.getContext('2d');
        const API_URL = '/predict';

        let currentFile = null;

        const CLASS_COLORS = {
            'wall': 'rgba(238, 108, 77, 0.7)',
            'window': 'rgba(6, 163, 213, 0.7)',
            'door': 'rgba(255, 203, 5, 0.7)'
        };

        const FILE_ICONS = {
            'image': '🖼️',
            'pdf': '📕',
            'cad': '📐'
        };

        // File type detection
        function getFileType(file) {
            const ext = file.name.split('.').pop().toLowerCase();
            if (['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp'].includes(ext)) {
                return 'image';
            } else if (ext === 'pdf') {
                return 'pdf';
            } else if (['dxf', 'dwg'].includes(ext)) {
                return 'cad';
            }
            return 'unknown';
        }

        // Format file size
        function formatFileSize(bytes) {
            if (bytes < 1024) return bytes + ' B';
            if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(2) + ' KB';
            return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
        }

        // Show error
        function showError(message) {
            errorMessage.textContent = message;
            errorMessage.classList.add('active');
            setTimeout(() => {
                errorMessage.classList.remove('active');
            }, 5000);
        }

        // Handle file selection
        function handleFileSelect(file) {
            if (!file) return;

            const fileType = getFileType(file);
            if (fileType === 'unknown') {
                showError('Unsupported file type. Please upload an image, PDF, or CAD file.');
                return;
            }

            currentFile = file;
            fileName.textContent = file.name;
            fileSize.textContent = formatFileSize(file.size);
            fileIcon.textContent = FILE_ICONS[fileType];
            selectedFileDiv.classList.add('active');
            analyzeBtn.disabled = false;

            // Show preview for images
            if (fileType === 'image') {
                const reader = new FileReader();
                reader.onload = (e) => {
                    preview.src = e.target.result;
                    preview.onload = () => {
                        placeholder.style.display = 'none';
                        imageContainer.classList.add('active');
                        canvas.width = preview.offsetWidth;
                        canvas.height = preview.offsetHeight;
                    };
                };
                reader.readAsDataURL(file);
            } else {
                placeholder.style.display = 'flex';
                imageContainer.classList.remove('active');
            }
        }

        // Click to upload
        dropZone.addEventListener('click', () => {
            fileInput.click();
        });

        fileInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            handleFileSelect(file);
        });

        // Drag and drop
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('drag-over');
        });

        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('drag-over');
        });

        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('drag-over');
            const file = e.dataTransfer.files[0];
            handleFileSelect(file);
        });

        // Clear button
        clearBtn.addEventListener('click', () => {
            currentFile = null;
            fileInput.value = '';
            selectedFileDiv.classList.remove('active');
            analyzeBtn.disabled = true;
            placeholder.style.display = 'flex';
            imageContainer.classList.remove('active');
            stats.style.display = 'none';
            jsonDisplay.textContent = 'No results yet. Upload and analyze a floor plan to see detection data.';
            ctx.clearRect(0, 0, canvas.width, canvas.height);
        });

        // Analyze button
        analyzeBtn.addEventListener('click', async () => {
            if (!currentFile) return;

            const formData = new FormData();
            formData.append('image', currentFile);

            analyzeBtn.disabled = true;
            loader.classList.add('active');
            jsonDisplay.textContent = 'Analyzing floor plan...';
            stats.style.display = 'none';

            try {
                const response = await fetch(API_URL, {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    const errorData = await response.json();
                    throw new Error(errorData.error || `HTTP error! status: ${response.status}`);
                }

                const data = await response.json();

                // Display JSON
                jsonDisplay.textContent = JSON.stringify(data, null, 2);

                // Count detections
                const counts = { wall: 0, window: 0, door: 0 };
                data.classes.forEach(cls => {
                    if (counts[cls.name] !== undefined) {
                        counts[cls.name]++;
                    }
                });

                wallCount.textContent = counts.wall;
                windowCount.textContent = counts.window;
                doorCount.textContent = counts.door;
                stats.style.display = 'grid';

                // For non-image files, show the processed result
                if (getFileType(currentFile) !== 'image') {
                    // The backend has processed the file, but we need to show it was successful
                    placeholder.innerHTML = '<div class="preview-placeholder-icon">✅</div><p>File processed successfully! See detection data below.</p>';
                    placeholder.style.display = 'flex';
                }

                // Draw bounding boxes (only if image is displayed)
                if (imageContainer.classList.contains('active')) {
                    drawBoxes(data);
                }

            } catch (error) {
                console.error('Analysis failed:', error);
                showError(`Analysis failed: ${error.message}`);
                jsonDisplay.textContent = `Error: ${error.message}`;
            } finally {
                analyzeBtn.disabled = false;
                loader.classList.remove('active');
            }
        });

        // Draw bounding boxes on canvas
        function drawBoxes(data) {
            if (!data.points || !data.Width || !data.Height) return;

            const scaleX = preview.offsetWidth / data.Width;
            const scaleY = preview.offsetHeight / data.Height;

            canvas.width = preview.offsetWidth;
            canvas.height = preview.offsetHeight;
            ctx.clearRect(0, 0, canvas.width, canvas.height);

            data.points.forEach((point, index) => {
                const className = data.classes[index].name;
                ctx.strokeStyle = CLASS_COLORS[className] || 'rgba(128, 128, 128, 0.7)';
                ctx.lineWidth = 3;

                const x = point.x1 * scaleX;
                const y = point.y1 * scaleY;
                const width = (point.x2 - point.x1) * scaleX;
                const height = (point.y2 - point.y1) * scaleY;

                ctx.strokeRect(x, y, width, height);
            });
        }

        // Redraw on window resize
        window.addEventListener('resize', () => {
            if (preview.src && jsonDisplay.textContent.includes('points')) {
                try {
                    const data = JSON.parse(jsonDisplay.textContent);
                    drawBoxes(data);
                } catch (e) {
                    // Ignore parse errors
                }
            }
        });
    </script>
</body>
</html>
'''


@application.route('/status', methods=['GET'])
def status():
    """Check which file formats are supported"""
    return jsonify({
        'status': 'running',
        'supported_formats': {
            'images': ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'tiff'],
            'pdf': PDF_SUPPORT,
            'cad': CAD_SUPPORT
        },
        'message': 'Upload images, PDFs, or DXF files for floor plan analysis'
    })


# ============================
# Entry Point
# ============================
if __name__ == '__main__':
    print("Starting Flask server...")
    application.run(host='0.0.0.0', port=5000)