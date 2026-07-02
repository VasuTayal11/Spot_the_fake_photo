import sys
import time
import cv2
import pickle
import numpy as np
from skimage import feature
import os

# LBP parameters (must match train.py)
numPoints = 24
radius = 8

def extract_features(image):
    features = []
    
    # 1. LBP (Texture)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = feature.local_binary_pattern(gray, numPoints, radius, method="uniform")
    (hist_lbp, _) = np.histogram(lbp.ravel(), bins=np.arange(0, numPoints + 3), range=(0, numPoints + 2))
    hist_lbp = hist_lbp.astype("float")
    hist_lbp /= (hist_lbp.sum() + 1e-7)
    features.extend(hist_lbp)
    
    # 2. Color Histogram (3D)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist_color = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist_color, hist_color)
    features.extend(hist_color.flatten())
    
    # 3. Laplacian Variance (Sharpness)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    features.append(lap_var / 1000.0)
    
    return np.array(features)

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
        
    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"Error: File '{image_path}' not found.")
        sys.exit(1)
        
    try:
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
    except FileNotFoundError:
        print("Error: model.pkl not found. Please run train.py first.")
        sys.exit(1)
        
    start_time = time.time()
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read '{image_path}'.")
        sys.exit(1)
        
    features = extract_features(img)
    
    # Predict using Random Forest
    prob = model.predict_proba([features])[0][1] # Probability of class 1 (SCREEN)
    
    end_time = time.time()
    latency_ms = (end_time - start_time) * 1000
    
    print(f"{prob:.2f}")
    print(f"Latency: {latency_ms:.2f} ms")

if __name__ == "__main__":
    main()
