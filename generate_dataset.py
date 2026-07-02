import os
import random
import cv2
import numpy as np
import requests
import concurrent.futures

REAL_DIR = "real"
SCREEN_DIR = "screen"

os.makedirs(REAL_DIR, exist_ok=True)
os.makedirs(SCREEN_DIR, exist_ok=True)

NUM_IMAGES = 80 # 80 real, 80 fake (160 total)
IMAGE_URL = "https://picsum.photos/800/600"

def apply_lighting_variety(img, is_screen=False):
    # Real photos might have varied lighting, but screens have a specific "glow"
    
    if is_screen:
        # Screens often have higher contrast, raised blacks (greyish blacks), and a blue tint
        alpha = random.uniform(1.0, 1.2) # Higher contrast
        beta = random.randint(10, 30)    # Raised brightness
        adjusted = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        
        # Add slight blue tint
        b, g, r = cv2.split(adjusted)
        b = cv2.add(b, random.randint(10, 25))
        adjusted = cv2.merge((b, g, r))
        
        # Add random localized glare (like a soft room light reflecting off the screen)
        if random.random() > 0.3:
            h, w = img.shape[:2]
            glare = np.zeros_like(img)
            cx, cy = random.randint(0, w), random.randint(0, h)
            radius = random.randint(100, 300)
            cv2.circle(glare, (cx, cy), radius, (200, 200, 255), -1)
            glare = cv2.GaussianBlur(glare, (151, 151), 0)
            adjusted = cv2.addWeighted(adjusted, 1.0, glare, random.uniform(0.1, 0.3), 0)
            
    else:
        # Real photos have natural variance
        alpha = random.uniform(0.8, 1.1)
        beta = random.randint(-20, 10)
        adjusted = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        
    return adjusted

def apply_screen_effect(img):
    # Apply the screen-specific lighting/contrast/blue-tint
    img = apply_lighting_variety(img, is_screen=True)
    
    # Apply a subtle pixel grid/Moire effect (since it's still a screen)
    h, w, c = img.shape
    x = np.arange(w)
    y = np.arange(h)
    X, Y = np.meshgrid(x, y)
    
    # Simple subtle wave for Moire
    freq = random.uniform(1.0, 2.0)
    wave = np.sin(freq * (X + Y))
    wave = (wave + 1) / 2
    wave_3d = np.stack([wave]*3, axis=-1)
    
    with_moire = (img.astype(np.float32) * (0.85 + 0.15 * wave_3d))
    with_moire = np.clip(with_moire, 0, 255).astype(np.uint8)
    
    # Slight blur mimicking camera focus on a screen
    final_img = cv2.GaussianBlur(with_moire, (3, 3), 0)
    return final_img

def process_image(idx):
    try:
        response = requests.get(IMAGE_URL, timeout=10)
        img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if img is None: return False
            
        # REAL IMAGE
        real_img = apply_lighting_variety(img, is_screen=False)
        real_path = os.path.join(REAL_DIR, f"real_{idx:03d}.jpg")
        cv2.imwrite(real_path, real_img)
        
        # SCREEN IMAGE
        screen_img = apply_screen_effect(img)
        screen_path = os.path.join(SCREEN_DIR, f"screen_{idx:03d}.jpg")
        cv2.imwrite(screen_path, screen_img)
        
        return True
    except Exception as e:
        print(f"Failed to process image {idx}: {e}")
        return False

def main():
    print(f"Generating {NUM_IMAGES * 2} images focused on lighting/contrast differences...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        list(executor.map(process_image, range(NUM_IMAGES)))
    print("Dataset generation complete!")

if __name__ == "__main__":
    main()
