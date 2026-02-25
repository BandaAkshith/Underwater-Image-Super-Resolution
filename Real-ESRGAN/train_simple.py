"""
Simple Fine-tuning script for Real-ESRGAN on CPU/MPS (Mac)
Uses paired LR-HR training data without complex degradation pipeline
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse

# Add Real-ESRGAN to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basicsr.archs.rrdbnet_arch import RRDBNet

class UnderwaterDataset(Dataset):
    """Simple paired LR-HR dataset for underwater images."""
    
    def __init__(self, hr_dir, lr_dir, patch_size=128):
        self.hr_dir = Path(hr_dir)
        self.lr_dir = Path(lr_dir)
        self.patch_size = patch_size
        
        # Get image files
        extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        self.hr_files = sorted([f for f in self.hr_dir.iterdir() if f.suffix.lower() in extensions])
        
        print(f"Found {len(self.hr_files)} image pairs")
    
    def __len__(self):
        return len(self.hr_files)
    
    def __getitem__(self, idx):
        hr_path = self.hr_files[idx]
        lr_path = self.lr_dir / hr_path.name
        
        # Read images
        hr_img = cv2.imread(str(hr_path))
        lr_img = cv2.imread(str(lr_path))
        
        if hr_img is None or lr_img is None:
            # Return random crop from another image if file read fails
            return self.__getitem__((idx + 1) % len(self))
        
        hr_img = cv2.cvtColor(hr_img, cv2.COLOR_BGR2RGB)
        lr_img = cv2.cvtColor(lr_img, cv2.COLOR_BGR2RGB)
        
        # Random crop
        lr_h, lr_w = lr_img.shape[:2]
        lr_patch = self.patch_size // 4  # LR patch size (scale is 4)
        
        if lr_h > lr_patch and lr_w > lr_patch:
            top = np.random.randint(0, lr_h - lr_patch)
            left = np.random.randint(0, lr_w - lr_patch)
            
            lr_img = lr_img[top:top+lr_patch, left:left+lr_patch]
            hr_img = hr_img[top*4:(top+lr_patch)*4, left*4:(left+lr_patch)*4]
        
        # Resize if needed
        lr_img = cv2.resize(lr_img, (self.patch_size//4, self.patch_size//4))
        hr_img = cv2.resize(hr_img, (self.patch_size, self.patch_size))
        
        # Random horizontal flip
        if np.random.random() > 0.5:
            lr_img = np.fliplr(lr_img).copy()
            hr_img = np.fliplr(hr_img).copy()
        
        # To tensor (CHW, normalized to [0, 1])
        lr_tensor = torch.from_numpy(lr_img.transpose(2, 0, 1)).float() / 255.0
        hr_tensor = torch.from_numpy(hr_img.transpose(2, 0, 1)).float() / 255.0
        
        return lr_tensor, hr_tensor


def load_pretrained_model(model, checkpoint_path):
    """Load pretrained weights."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Handle different checkpoint formats
    if 'params_ema' in checkpoint:
        state_dict = checkpoint['params_ema']
    elif 'params' in checkpoint:
        state_dict = checkpoint['params']
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=True)
    print(f"Loaded pretrained model from {checkpoint_path}")
    return model


def calculate_psnr(img1, img2):
    """Calculate PSNR between two tensors."""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def train(args):
    # Device setup
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS (Metal Performance Shaders)")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    # Create model
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32
    )
    
    # Load pretrained weights
    model = load_pretrained_model(model, args.pretrained)
    model = model.to(device)
    model.train()
    
    # Dataset and dataloader
    dataset = UnderwaterDataset(args.hr_dir, args.lr_dir, patch_size=args.patch_size)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Use 0 for MPS compatibility
        pin_memory=False
    )
    
    # Loss and optimizer
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_step, gamma=0.5)
    
    # Create output directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Training loop
    iteration = 0
    best_psnr = 0
    
    print(f"\nStarting training for {args.iterations} iterations...")
    print(f"Batch size: {args.batch_size}, Patch size: {args.patch_size}")
    print(f"Learning rate: {args.lr}")
    print("-" * 50)
    
    pbar = tqdm(total=args.iterations, desc="Training")
    
    while iteration < args.iterations:
        for lr_imgs, hr_imgs in dataloader:
            if iteration >= args.iterations:
                break
            
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)
            
            # Forward
            sr_imgs = model(lr_imgs)
            loss = criterion(sr_imgs, hr_imgs)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Calculate PSNR
            with torch.no_grad():
                psnr = calculate_psnr(sr_imgs.clamp(0, 1), hr_imgs)
            
            iteration += 1
            pbar.update(1)
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'psnr': f'{psnr:.2f}'})
            
            # Save checkpoint
            if iteration % args.save_freq == 0:
                checkpoint_path = save_dir / f"net_g_{iteration}.pth"
                torch.save({'params': model.state_dict()}, checkpoint_path)
                print(f"\n[Iter {iteration}] Saved checkpoint to {checkpoint_path}")
                
                if psnr > best_psnr:
                    best_psnr = psnr
                    best_path = save_dir / "net_g_best.pth"
                    torch.save({'params': model.state_dict()}, best_path)
                    print(f"[Iter {iteration}] New best PSNR: {best_psnr:.2f}")
            
            # Learning rate decay
            if iteration % args.lr_decay_step == 0:
                scheduler.step()
                print(f"\n[Iter {iteration}] LR decayed to {scheduler.get_last_lr()[0]:.6f}")
    
    pbar.close()
    
    # Save final model
    final_path = save_dir / "net_g_latest.pth"
    torch.save({'params': model.state_dict()}, final_path)
    print(f"\nTraining complete! Final model saved to {final_path}")
    print(f"Best PSNR: {best_psnr:.2f}")


def main():
    parser = argparse.ArgumentParser(description='Simple Real-ESRGAN Fine-tuning')
    parser.add_argument('--hr_dir', type=str, default='../dataset/hr', help='HR images directory')
    parser.add_argument('--lr_dir', type=str, default='../dataset/lr', help='LR images directory')
    parser.add_argument('--pretrained', type=str, default='weights/RealESRGAN_x4plus.pth', help='Pretrained model')
    parser.add_argument('--save_dir', type=str, default='experiments/finetune_underwater', help='Save directory')
    parser.add_argument('--iterations', type=int, default=2000, help='Total training iterations')
    parser.add_argument('--batch_size', type=int, default=2, help='Batch size')
    parser.add_argument('--patch_size', type=int, default=128, help='Training patch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--lr_decay_step', type=int, default=1000, help='LR decay step')
    parser.add_argument('--save_freq', type=int, default=500, help='Save checkpoint frequency')
    
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
