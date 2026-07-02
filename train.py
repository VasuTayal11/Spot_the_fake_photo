import os
import cv2
import glob
import pickle
import numpy as np
from skimage import feature
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

REAL_DIR = "real"
SCREEN_DIR = "screen"

# LBP parameters
numPoints = 24
radius = 8

def extract_features(image):
    """
    Extracts a combination of features:
    1. Local Binary Pattern (Texture / Grids)
    2. Color Histogram (Screen Glow / Blue Tint)
    3. Laplacian Variance (Blur / Edge Sharpness)
    """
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
    # Use fewer bins (8x8x8) to keep feature vector small
    hist_color = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist_color, hist_color)
    features.extend(hist_color.flatten())
    
    # 3. Laplacian Variance (Sharpness)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    # Normalize roughly so it doesn't dominate other features
    features.append(lap_var / 1000.0)
    
    return np.array(features)

def main():
    print("Extracting multi-features from images...")
    data = []
    labels = []
    
    real_images = glob.glob(os.path.join(REAL_DIR, "*.jpg"))
    screen_images = glob.glob(os.path.join(SCREEN_DIR, "*.jpg"))
    
    print(f"Found {len(real_images)} real and {len(screen_images)} screen images.")
    
    for path in real_images:
        img = cv2.imread(path)
        if img is not None:
            data.append(extract_features(img))
            labels.append(0)
            
    for path in screen_images:
        img = cv2.imread(path)
        if img is not None:
            data.append(extract_features(img))
            labels.append(1)
            
    print(f"Total valid samples: {len(data)}")
    
    (trainData, testData, trainLabels, testLabels) = train_test_split(
        data, labels, test_size=0.2, random_state=42)
        
    print("Performing Hyperparameter Tuning with GridSearchCV...")
    rf = RandomForestClassifier(random_state=42)
    
    # Define the parameter grid
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    from sklearn.model_selection import GridSearchCV
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, 
                               cv=3, n_jobs=-1, verbose=2, scoring='accuracy')
                               
    grid_search.fit(trainData, trainLabels)
    
    print(f"Best parameters found: {grid_search.best_params_}")
    
    # Use the best model
    best_model = grid_search.best_estimator_
    
    predictions = best_model.predict(testData)
    acc = accuracy_score(testLabels, predictions)
    print(f"Validation Accuracy with Tuned Model: {acc * 100:.2f}%")
    
    with open("model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    print("Tuned model saved to model.pkl")

if __name__ == "__main__":
    main()
