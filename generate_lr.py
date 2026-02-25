"""
Generate Low-Resolution images from High-Resolution images
Downscales by 4x to create training pairs for Real-ESRGAN
"""

import os
import cv2
from pathlib import Path
from tqdm import tqdm

def generate_lr_images(hr_dir, lr_dir, scale=4):
    """
    Generate low-resolution images by downscaling HR images.
    
    Args:
        hr_dir: Path to high-resolution images
        lr_dir: Path to save low-resolution images
        scale: Downscaling factor (default: 4)
    """
    hr_path = Path(hr_dir)
    lr_path = Path(lr_dir)
    lr_path.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    hr_images = [f for f in hr_path.iterdir() if f.suffix.lower() in image_extensions]
    
    print(f"Found {len(hr_images)} HR images")
    print(f"Generating LR images with scale factor: 1/{scale}")
    
    for img_path in tqdm(hr_images, desc="Generating LR images"):
        # Read HR image
        hr_img = cv2.imread(str(img_path))
        
        if hr_img is None:
            print(f"Warning: Could not read {img_path}")
            continue
        
        # Get original dimensions
        h, w = hr_img.shape[:2]
        
        # Calculate new dimensions (must be divisible by scale)
        new_h = (h // scale) 
        new_w = (w // scale)
        
        # Downscale using bicubic interpolation
        lr_img = cv2.resize(hr_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Save LR image
        output_path = lr_path / img_path.name
        cv2.imwrite(str(output_path), lr_img)
    
    print(f"\nDone! Generated {len(hr_images)} LR images in {lr_dir}")

if __name__ == "__main__":
    # Paths
    hr_directory = "dataset/hr"
    lr_directory = "dataset/lr"
    
    generate_lr_images(hr_directory, lr_directory, scale=4)
