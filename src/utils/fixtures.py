import os
import urllib.request
import random
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np

def add_noise(image):
    """Add random Gaussian-style noise to an image."""
    img_array = np.array(image).astype(np.float32)
    noise = np.random.normal(0, 30, img_array.shape)
    noisy_img = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_img)

def expand_fixtures(target_dir, count=100):
    os.makedirs(target_dir, exist_ok=True)
    print(f"Expanding fixtures to {target_dir}...")

    for i in range(count):
        filename = f"calib_{i:03d}.jpg"
        filepath = os.path.join(target_dir, filename)
        
        # Download a random high-res image (2K range)
        # Using picsum.photos for reliability
        url = f"https://picsum.photos/2560/1440?random={i}"
        
        try:
            print(f"[{i+1}/{count}] Downloading {url}...")
            urllib.request.urlretrieve(url, filepath)
            
            with Image.open(filepath) as img:
                img = img.convert("RGB")
                
                # Apply transformations to create "varied quality"
                # 0-49: Keepers (Clean)
                # 50-69: High ISO / Noise
                # 70-89: Soft / Blurry
                # 90-99: Compressed / Dark
                
                if i >= 50 and i < 70:
                    img = add_noise(img)
                    img.save(filepath, "JPEG", quality=90)
                elif i >= 70 and i < 90:
                    blur_radius = random.uniform(2, 5)
                    img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                    img.save(filepath, "JPEG", quality=90)
                elif i >= 90:
                    # Low quality JPEG + Underexposure
                    enhancer = ImageEnhance.Brightness(img)
                    img = enhancer.enhance(0.5)
                    img.save(filepath, "JPEG", quality=15)
                else:
                    # Just resave to ensure it's a standard JPEG
                    img.save(filepath, "JPEG", quality=95)
                    
        except Exception as e:
            print(f"Failed to process image {i}: {e}")

if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    target = os.path.join(root, "tests", "fixtures_large")
    expand_fixtures(target, 100)
