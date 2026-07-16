import torch
from src.training_state import TrainingState

def save_best_model(model, file_path):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), file_path)

def save_last_checkpoint(
    model,
    optimizer,
    training_state,
    file_path,
):
    file_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_state": training_state.to_dict(),
    }

    torch.save(checkpoint, file_path)

def load_last_checkpoint(
        model, 
        optimizer, 
        file_path, 
        device,
):
    
    if not file_path.exists():
        print("No checkpoint found. Starting training from scratch.")
        return None
    
    try:
        checkpoint = torch.load(file_path, map_location=device)
        training_state = TrainingState.from_dict(checkpoint["training_state"]) 

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])


        print(f"Checkpoint loaded. Resuming training from epoch {training_state.epoch}.")
        return training_state

    except Exception as e:
        print("Warning: checkpoint could not be loaded.")
        print(f"Reason: {e}")
        print("Starting training from scratch.")

        return None