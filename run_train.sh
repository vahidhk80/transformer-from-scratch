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

GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())")

echo "Starting training with ${GPU_COUNT} GPU(s)..."

if [ "$GPU_COUNT" -gt 1 ]; then
    torchrun \
        --standalone \
        --nproc_per_node="$GPU_COUNT" \
        main.py
else
    python main.py
fi

echo "Files available before archiving:"
find /kaggle/working -maxdepth 4 -type f -print

echo "Creating training artifact archive..."

if tar -czf /kaggle/working/training_artifacts.tar.gz \
    -C /kaggle/working \
    checkpoints \
    outputs
then 
    echo "Training artifacts archived successfully."
    echo "Artifacts saved to:"
    echo "/kaggle/working/training_artifacts.tar.gz"
else
    echo "Failes to creatre training artifacts archive."
    exit 1
fi