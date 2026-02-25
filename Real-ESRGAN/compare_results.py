"""
Compare results between pretrained and fine-tuned Real-ESRGAN models
Calculates PSNR, SSIM metrics and creates visual comparisons
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
from tqdm import tqdm

def calculate_metrics(img1, img2):
    """Calculate PSNR and SSIM between two images."""
    # Ensure same size
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    # Convert to float
    img1_float = img1.astype(np.float64)
    img2_float = img2.astype(np.float64)
    
    # Calculate PSNR
    psnr_value = psnr(img1_float, img2_float, data_range=255)
    
    # Calculate SSIM (for color images)
    ssim_value = ssim(img1_float, img2_float, channel_axis=2, data_range=255)
    
    return psnr_value, ssim_value

def run_inference(model_path, input_path, output_dir, model_name="RealESRGAN_x4plus"):
    """Run Real-ESRGAN inference."""
    import subprocess
    
    os.makedirs(output_dir, exist_ok=True)
    
    cmd = [
        sys.executable,
        "inference_realesrgan.py",
        "-n", model_name,
        "-i", input_path,
        "-o", output_dir,
        "--fp32"
    ]
    
    if model_path and os.path.exists(model_path):
        cmd.extend(["--model_path", model_path])
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
    return result.returncode == 0

def create_comparison_figure(lr_img, hr_img, pretrained_img, finetuned_img=None, save_path=None):
    """Create side-by-side comparison figure."""
    if finetuned_img is not None:
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        titles = ['LR Input', 'Ground Truth HR', 'Pretrained Output', 'Fine-tuned Output']
        images = [lr_img, hr_img, pretrained_img, finetuned_img]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        titles = ['LR Input', 'Ground Truth HR', 'Pretrained Output']
        images = [lr_img, hr_img, pretrained_img]
    
    for ax, img, title in zip(axes, images, titles):
        # Convert BGR to RGB for display
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(title)
        ax.axis('off')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def compare_models(hr_dir, lr_dir, pretrained_dir, finetuned_dir=None, num_samples=10):
    """Compare pretrained vs fine-tuned model outputs."""
    
    hr_path = Path(hr_dir)
    lr_path = Path(lr_dir)
    pretrained_path = Path(pretrained_dir)
    finetuned_path = Path(finetuned_dir) if finetuned_dir else None
    
    # Get image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    hr_images = sorted([f for f in hr_path.iterdir() if f.suffix.lower() in image_extensions])
    
    # Sample images
    if num_samples < len(hr_images):
        indices = np.linspace(0, len(hr_images)-1, num_samples, dtype=int)
        hr_images = [hr_images[i] for i in indices]
    
    results = {
        'pretrained': {'psnr': [], 'ssim': []},
        'finetuned': {'psnr': [], 'ssim': []}
    }
    
    print(f"\n{'='*60}")
    print("COMPARING MODEL OUTPUTS")
    print(f"{'='*60}\n")
    
    os.makedirs('comparisons', exist_ok=True)
    
    for i, hr_file in enumerate(tqdm(hr_images, desc="Processing images")):
        filename = hr_file.stem
        
        # Load images
        hr_img = cv2.imread(str(hr_file))
        lr_file = lr_path / hr_file.name
        lr_img = cv2.imread(str(lr_file))
        
        # Find pretrained output
        pretrained_file = pretrained_path / f"{filename}_out.png"
        if not pretrained_file.exists():
            pretrained_file = pretrained_path / f"{filename}.png"
        
        if not pretrained_file.exists():
            print(f"Skipping {filename} - pretrained output not found")
            continue
            
        pretrained_img = cv2.imread(str(pretrained_file))
        
        # Calculate metrics for pretrained
        psnr_pre, ssim_pre = calculate_metrics(hr_img, pretrained_img)
        results['pretrained']['psnr'].append(psnr_pre)
        results['pretrained']['ssim'].append(ssim_pre)
        
        # Check for fine-tuned output
        finetuned_img = None
        if finetuned_path and finetuned_path.exists():
            finetuned_file = finetuned_path / f"{filename}_out.png"
            if not finetuned_file.exists():
                finetuned_file = finetuned_path / f"{filename}.png"
            
            if finetuned_file.exists():
                finetuned_img = cv2.imread(str(finetuned_file))
                psnr_fine, ssim_fine = calculate_metrics(hr_img, finetuned_img)
                results['finetuned']['psnr'].append(psnr_fine)
                results['finetuned']['ssim'].append(ssim_fine)
        
        # Create comparison figure
        # Resize LR for display
        lr_display = cv2.resize(lr_img, (hr_img.shape[1], hr_img.shape[0]), 
                                interpolation=cv2.INTER_NEAREST)
        
        save_path = f"comparisons/comparison_{i:03d}_{filename}.png"
        create_comparison_figure(lr_display, hr_img, pretrained_img, finetuned_img, save_path)
    
    # Print summary
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}\n")
    
    if results['pretrained']['psnr']:
        print("PRETRAINED MODEL:")
        print(f"  Average PSNR: {np.mean(results['pretrained']['psnr']):.2f} dB")
        print(f"  Average SSIM: {np.mean(results['pretrained']['ssim']):.4f}")
    
    if results['finetuned']['psnr']:
        print("\nFINE-TUNED MODEL:")
        print(f"  Average PSNR: {np.mean(results['finetuned']['psnr']):.2f} dB")
        print(f"  Average SSIM: {np.mean(results['finetuned']['ssim']):.4f}")
        
        # Improvement
        psnr_improvement = np.mean(results['finetuned']['psnr']) - np.mean(results['pretrained']['psnr'])
        ssim_improvement = np.mean(results['finetuned']['ssim']) - np.mean(results['pretrained']['ssim'])
        
        print(f"\nIMPROVEMENT:")
        print(f"  PSNR: {'+' if psnr_improvement > 0 else ''}{psnr_improvement:.2f} dB")
        print(f"  SSIM: {'+' if ssim_improvement > 0 else ''}{ssim_improvement:.4f}")
    
    return results

def batch_inference(lr_dir, output_dir, model_name="RealESRGAN_x4plus", model_path=None):
    """Run batch inference on all LR images."""
    import subprocess
    
    print(f"\nRunning batch inference...")
    print(f"  Input: {lr_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Model: {model_name}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    cmd = [
        sys.executable,
        "inference_realesrgan.py",
        "-n", model_name,
        "-i", lr_dir,
        "-o", output_dir,
        "--fp32"
    ]
    
    if model_path:
        cmd.extend(["--model_path", model_path])
    
    result = subprocess.run(cmd)
    return result.returncode == 0

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Compare Real-ESRGAN model outputs')
    parser.add_argument('--hr_dir', type=str, default='../dataset/hr', help='HR images directory')
    parser.add_argument('--lr_dir', type=str, default='../dataset/lr', help='LR images directory')
    parser.add_argument('--pretrained_dir', type=str, default='results_pretrained', help='Pretrained model outputs')
    parser.add_argument('--finetuned_dir', type=str, default='results_finetuned', help='Fine-tuned model outputs')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to compare')
    parser.add_argument('--run_inference', action='store_true', help='Run inference before comparison')
    parser.add_argument('--finetuned_model', type=str, default=None, help='Path to fine-tuned model')
    
    args = parser.parse_args()
    
    # Run inference if requested
    if args.run_inference:
        print("\n" + "="*60)
        print("RUNNING INFERENCE WITH PRETRAINED MODEL")
        print("="*60)
        batch_inference(args.lr_dir, args.pretrained_dir)
        
        if args.finetuned_model and os.path.exists(args.finetuned_model):
            print("\n" + "="*60)
            print("RUNNING INFERENCE WITH FINE-TUNED MODEL")
            print("="*60)
            batch_inference(args.lr_dir, args.finetuned_dir, model_path=args.finetuned_model)
    
    # Compare results
    finetuned_dir = args.finetuned_dir if os.path.exists(args.finetuned_dir) else None
    results = compare_models(
        args.hr_dir, 
        args.lr_dir, 
        args.pretrained_dir, 
        finetuned_dir,
        args.num_samples
    )
