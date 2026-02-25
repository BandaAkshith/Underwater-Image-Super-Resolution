#!/bin/bash
# ============================================================
# Underwater Image Super-Resolution Pipeline
# Using Real-ESRGAN with Fine-tuning
# ============================================================

set -e

PYTHON="/opt/homebrew/bin/python3.11"
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "============================================================"
echo "UNDERWATER IMAGE SUPER-RESOLUTION PIPELINE"
echo "============================================================"

# Step 1: Prepare dataset (if needed)
prepare_dataset() {
    echo ""
    echo "[Step 1] Preparing dataset..."
    
    if [ ! -d "../dataset/hr" ]; then
        mkdir -p ../dataset/hr ../dataset/lr
        cp -r ../UIEB/reference-890/* ../dataset/hr/
        echo "Copied HR images to dataset/hr"
        
        cd ..
        $PYTHON generate_lr.py
        cd Real-ESRGAN
        echo "Generated LR images in dataset/lr"
    else
        echo "Dataset already prepared"
    fi
}

# Step 2: Run baseline inference
run_baseline() {
    echo ""
    echo "[Step 2] Running baseline inference with pretrained model..."
    
    mkdir -p results_pretrained
    $PYTHON inference_realesrgan.py -n RealESRGAN_x4plus -i ../dataset/lr -o results_pretrained --fp32
    echo "Baseline results saved in results_pretrained/"
}

# Step 3: Fine-tune the model
run_finetuning() {
    echo ""
    echo "[Step 3] Fine-tuning Real-ESRGAN on underwater images..."
    echo "This may take several hours depending on your hardware."
    echo ""
    
    $PYTHON realesrgan/train.py -opt options/finetune_underwater.yml
}

# Step 4: Run inference with fine-tuned model
run_finetuned_inference() {
    echo ""
    echo "[Step 4] Running inference with fine-tuned model..."
    
    # Find the latest checkpoint
    CHECKPOINT=$(ls -t experiments/finetune_RealESRGAN_underwater/models/*.pth 2>/dev/null | head -1)
    
    if [ -z "$CHECKPOINT" ]; then
        echo "No fine-tuned model found. Run fine-tuning first."
        return 1
    fi
    
    mkdir -p results_finetuned
    $PYTHON inference_realesrgan.py -n RealESRGAN_x4plus --model_path "$CHECKPOINT" -i ../dataset/lr -o results_finetuned --fp32
    echo "Fine-tuned results saved in results_finetuned/"
}

# Step 5: Compare results
compare_results() {
    echo ""
    echo "[Step 5] Comparing results..."
    
    FINETUNED_DIR=""
    if [ -d "results_finetuned" ]; then
        FINETUNED_DIR="--finetuned_dir results_finetuned"
    fi
    
    $PYTHON compare_results.py --hr_dir ../dataset/hr --lr_dir ../dataset/lr --pretrained_dir results_pretrained $FINETUNED_DIR --num_samples 20
}

# Main menu
show_menu() {
    echo ""
    echo "Available commands:"
    echo "  1. prepare    - Prepare dataset (HR/LR pairs)"
    echo "  2. baseline   - Run baseline inference"
    echo "  3. finetune   - Fine-tune model (takes hours)"
    echo "  4. infer      - Run fine-tuned inference"
    echo "  5. compare    - Compare results with metrics"
    echo "  6. all        - Run full pipeline"
    echo ""
}

# Parse arguments
case "$1" in
    prepare)
        prepare_dataset
        ;;
    baseline)
        run_baseline
        ;;
    finetune)
        run_finetuning
        ;;
    infer)
        run_finetuned_inference
        ;;
    compare)
        compare_results
        ;;
    all)
        prepare_dataset
        run_baseline
        run_finetuning
        run_finetuned_inference
        compare_results
        ;;
    *)
        show_menu
        echo "Usage: $0 {prepare|baseline|finetune|infer|compare|all}"
        ;;
esac
