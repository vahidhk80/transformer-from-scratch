import torch
from src.training_state import TrainingState
from pathlib import Path
import json

def save_best_model(
        model: torch.nn.Module, 
        file_path: Path
        ) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), file_path)

def save_last_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    training_state: TrainingState,
    file_path: Path,
) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_state": training_state.to_dict(),
    }

    torch.save(checkpoint, file_path)

def load_last_checkpoint(
        model: torch.nn.Module, 
        optimizer: torch.optim.Optimizer, 
        file_path: Path, 
        device: torch.device,
) -> TrainingState | None:
    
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

def save_experiment_config(
        args,
        output_file,
):
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with output_file.open(
        "w",
        encoding="utf-8",

    ) as file:
        json.dump(
            vars(args),
            file,
            indent=4,
        )