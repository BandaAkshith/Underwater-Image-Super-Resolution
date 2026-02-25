"""
Generate meta_info txt file for Real-ESRGAN training
"""

import os
from pathlib import Path

def generate_meta_info(hr_dir, output_file):
    """Generate meta info file for dataset."""
    hr_path = Path(hr_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    hr_images = [f for f in hr_path.iterdir() if f.suffix.lower() in image_extensions]
    
    with open(output_file, 'w') as f:
        for img_path in sorted(hr_images):
            # Format: filename (channels, height, width)
            f.write(f"{img_path.name}\n")
    
    print(f"Generated meta_info with {len(hr_images)} entries at {output_file}")

if __name__ == "__main__":
    hr_directory = "../dataset/hr"
    output = "../dataset/meta_info_underwater.txt"
    generate_meta_info(hr_directory, output)
