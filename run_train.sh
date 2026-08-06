#!/bin/bash

echo "Installing requirements..."
pip install -r requirements.txt

echo "Checking GPU..."
python -c "
import torch 
print('CUDA:', torch.cuda.is_available()) 
print('GPU count:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
"

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())")

echo "Starting training with ${GPU_COUNT} GPU(s)..."

if [ "$GPU_COUNT" -gt 1 ]; then
    torchrun \
        --standalone \
        --nproc_per_node="$GPU_COUNT" \
        main.py "$@"
else
    python main.py "$@"
fi

echo "Creating training artifact archive..."

ARTIFACT_ITEMS=()

if [ -d "$PROJECT_DIR/checkpoints" ]; then
    ARTIFACT_ITEMS+=("checkpoints")
fi

if [ -d "$PROJECT_DIR/outputs" ]; then
    ARTIFACT_ITEMS+=("outputs")
fi

if [ ${#ARTIFACT_ITEMS[@]} -gt 0 ]; then
    tar -czf "$PROJECT_DIR/training_artifacts.tar.gz" \
        -C "$PROJECT_DIR" \
        "${ARTIFACT_ITEMS[@]}"

    echo "Training artifact archive created:"
    echo "$PROJECT_DIR/training_artifacts.tar.gz"
else
    echo "No checkpoint or output directories were found."
fi