"""
Underwater Image Enhancement Web App
Upload a low-resolution underwater image and get a 4x enhanced version
Uses pretrained Real-ESRGAN (better visual quality)
"""

import gradio as gr
import torch
import cv2
import numpy as np
import os
import sys

# Add Real-ESRGAN to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

# Global model variable
upsampler = None

def load_model():
    """Load the pretrained Real-ESRGAN model (better visual quality)."""
    global upsampler
    
    if upsampler is not None:
        return upsampler
    
    print("Loading Real-ESRGAN model...")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32)
    
    # Use pretrained model - better sharpness for real images
    upsampler = RealESRGANer(
        scale=4,
        model_path="weights/RealESRGAN_x4plus.pth",
        model=model,
        tile=256,
        tile_pad=10,
        pre_pad=0,
        half=False
    )
    
    print("Model loaded!")
    return upsampler

def enhance_image(input_image):
    """Enhance the input image."""
    
    if input_image is None:
        return None
    
    upsampler = load_model()
    
    # Convert from RGB to BGR
    img = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
    
    try:
        output, _ = upsampler.enhance(img, outscale=4)
        output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        return output_rgb
    except Exception as e:
        print(f"Error: {e}")
        return None

# Create Gradio interface
with gr.Blocks(title="Underwater Image Enhancement") as demo:
    gr.Markdown(
        """
        # 🌊 Underwater Image Enhancement
        
        Upload any underwater image to **upscale 4x** with enhanced clarity.
        
        Uses **Real-ESRGAN** - state-of-the-art super-resolution model.
        """
    )
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(
                label="📥 Upload Image (Low Resolution)",
                type="numpy",
                height=400
            )
            enhance_btn = gr.Button("🚀 Enhance 4x", variant="primary", size="lg")
        
        with gr.Column():
            output_image = gr.Image(
                label="📤 Enhanced Image (4x Resolution)",
                type="numpy",
                height=400
            )
    
    gr.Markdown(
        """
        ---
        ### ℹ️ Tips
        - Works with any image, optimized for underwater scenes
        - Large images are processed in tiles (may take longer)
        - Output resolution = Input resolution × 4
        """
    )
    
    # Connect button to function
    enhance_btn.click(
        fn=enhance_image,
        inputs=input_image,
        outputs=output_image
    )
    
    # Examples
    gr.Examples(
        examples=[
            ["sample_lr/10_img_.png"],
            ["sample_lr/100_img_.png"],
            ["sample_lr/101_img_.png"],
        ],
        inputs=input_image,
        label="Example Images"
    )

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🌊 Underwater Image Enhancement Web App")
    print("="*50 + "\n")
    
    # Pre-load model
    load_model()
    
    # Launch web app
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True
    )
