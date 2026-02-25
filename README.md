# Underwater Image Super-Resolution with Real-ESRGAN

A pipeline to enhance underwater images using Real-ESRGAN, fine-tuned on the UIEB dataset.

## 🎯 What This Does

1. Takes a blurry underwater image
2. Upscales it 4×
3. Improves clarity
4. Reduces underwater distortion

## 📁 Project Structure

```
untitled folder 2/
├── UIEB/                     # Original UIEB dataset
│   ├── raw-890/              # Raw underwater images
│   └── reference-890/        # Reference (clean) images
├── dataset/                  # Processed dataset
│   ├── hr/                   # High-resolution images (from reference-890)
│   └── lr/                   # Low-resolution images (4× downscaled)
├── Real-ESRGAN/              # Real-ESRGAN repository
│   ├── options/
│   │   └── finetune_underwater.yml  # Fine-tuning config
│   ├── weights/
│   │   └── RealESRGAN_x4plus.pth    # Pretrained model
│   ├── results_pretrained/   # Pretrained model outputs
│   ├── results_finetuned/    # Fine-tuned model outputs
│   ├── comparisons/          # Visual comparisons
│   ├── compare_results.py    # Comparison script
│   └── run_pipeline.sh       # Pipeline runner
├── generate_lr.py            # Script to generate LR images
└── RealESRGAN_x4plus.pth     # Pretrained model weights
```

## 🚀 Quick Start

### 1. Dataset is Ready ✅
- HR images: `dataset/hr/` (890 images)
- LR images: `dataset/lr/` (890 images, 4× downscaled)

### 2. Run Baseline Inference

```bash
cd Real-ESRGAN
/opt/homebrew/bin/python3.11 inference_realesrgan.py -n RealESRGAN_x4plus -i ../dataset/lr/10_img_.png -o results_pretrained --fp32
```

### 3. Fine-tune on Underwater Images

```bash
/opt/homebrew/bin/python3.11 realesrgan/train.py -opt options/finetune_underwater.yml
```

Training configuration:
- **Total iterations**: 50,000 (adjustable)
- **Batch size**: 4
- **Learning rate**: 1e-4
- **Validation frequency**: Every 5,000 iterations

### 4. Run Inference with Fine-tuned Model

After training, use the latest checkpoint:

```bash
/opt/homebrew/bin/python3.11 inference_realesrgan.py -n RealESRGAN_x4plus \
    --model_path experiments/finetune_RealESRGAN_underwater/models/net_g_latest.pth \
    -i ../dataset/lr -o results_finetuned --fp32
```

### 5. Compare Results

```bash
/opt/homebrew/bin/python3.11 compare_results.py \
    --hr_dir ../dataset/hr \
    --lr_dir ../dataset/lr \
    --pretrained_dir results_pretrained \
    --finetuned_dir results_finetuned \
    --num_samples 20
```

## 📊 Metrics

The comparison script calculates:
- **PSNR** (Peak Signal-to-Noise Ratio) - Higher is better
- **SSIM** (Structural Similarity Index) - Higher is better (max 1.0)

### Current Baseline Results (Pretrained Model)
- PSNR: ~21.78 dB
- SSIM: ~0.61

## 📝 Fine-tuning Configuration

Key parameters in `options/finetune_underwater.yml`:

```yaml
# Training
total_iter: 50000          # Total iterations (20k-50k is enough)
batch_size_per_gpu: 4      # Reduce if OOM
lr: 1e-4                   # Learning rate

# Validation
val_freq: 5000             # Validate every 5k iterations

# Checkpoints
save_checkpoint_freq: 5000 # Save every 5k iterations
```

## 🔧 Adjustments

### Memory Issues (OOM)
Reduce batch size in `finetune_underwater.yml`:
```yaml
batch_size_per_gpu: 2  # or 1
```

### Faster Training
Reduce iterations:
```yaml
total_iter: 20000
```

### Better Quality (Longer Training)
Increase iterations:
```yaml
total_iter: 100000
```

## 📈 Expected Improvements After Fine-tuning

After fine-tuning on underwater images, expect:
- Better underwater color reproduction
- Sharper edges on marine life
- Reduced blue/green color cast
- Improved contrast in murky areas

## 🛠 Pipeline Script

Use the convenience script:

```bash
./run_pipeline.sh baseline    # Run pretrained inference
./run_pipeline.sh finetune    # Start fine-tuning
./run_pipeline.sh compare     # Compare results
```

## 📚 References

- [Real-ESRGAN GitHub](https://github.com/xinntao/Real-ESRGAN)
- [UIEB Dataset](http://li-chongyi.github.io/proj_benchmark)
- [Real-ESRGAN Paper](https://arxiv.org/abs/2107.10833)
