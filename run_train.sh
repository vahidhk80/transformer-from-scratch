#!/bin/bash

echo "Checking GPU..."
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count()); [print(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"

echo "Installing requirements..."
pip install -r requirements.txt

echo "Starting training..."
python main.py