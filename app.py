import base64
import cv2
import numpy as np
import pickle
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from skimage import feature
import os

app = Flask(__name__)
CORS(app)

MODEL_PATH = "model.pkl"

def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None

model = load_model()

# LBP parameters
numPoints = 24
radius = 8

def extract_features(image):
    features = []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = feature.local_binary_pattern(gray, numPoints, radius, method="uniform")
    (hist_lbp, _) = np.histogram(lbp.ravel(), bins=np.arange(0, numPoints + 3), range=(0, numPoints + 2))
    hist_lbp = hist_lbp.astype("float")
    hist_lbp /= (hist_lbp.sum() + 1e-7)
    features.extend(hist_lbp)
    
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist_color = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist_color, hist_color)
    features.extend(hist_color.flatten())
    
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    features.append(lap_var / 1000.0)
    
    return np.array(features)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model
    if model is None:
        model = load_model()
        if model is None:
            return jsonify({"error": "Model not loaded. Please train the model first."}), 500
        
    data = request.json
    if not data or 'image' not in data:
        return jsonify({"error": "No image data provided"}), 400
        
    try:
        encoded_data = data['image'].split(',')[1]
        nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({"error": "Failed to decode image"}), 400
            
        features = extract_features(img)
        prob = model.predict_proba([features])[0][1]
        
        # We can set dynamic threshold here if needed, defaults to 0.5
        result = "SCREEN" if prob > 0.5 else "REAL"
        
        return jsonify({
            "probability": float(prob),
            "result": result
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
