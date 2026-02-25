"""
Enhance a single underwater image using fine-tuned Real-ESRGAN
Usage: python enhance_image.py path/to/your/image.jpg
"""

import sys
import os

def enhance(input_path, output_dir="enhanced_output"):
    """Enhance an image using the fine-tuned model."""
    
    # Check input exists
    if not os.path.exists(input_path):
        print(f"Error: File not found: {input_path}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Run inference
    model_path = "experiments/finetune_underwater/net_g_latest.pth"
    cmd = f'/opt/homebrew/bin/python3.11 inference_realesrgan.py -n RealESRGAN_x4plus --model_path {model_path} -i "{input_path}" -o {output_dir} --fp32 --tile 256'
    
    print(f"Enhancing: {input_path}")
    print(f"Output will be saved to: {output_dir}/")
    print("-" * 50)
    
    os.system(cmd)
    
    # Get output filename
    basename = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(output_dir, f"{basename}_out.png")
    
    if os.path.exists(output_path):
        print("-" * 50)
        print(f"Done! Enhanced image saved to: {output_path}")
        # Open the output folder
        os.system(f'open "{output_dir}"')
    else:
        print("Enhancement may still be processing for large images...")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python enhance_image.py <path_to_image>")
        print("Example: python enhance_image.py ~/Downloads/underwater.jpg")
    else:
        enhance(sys.argv[1])
