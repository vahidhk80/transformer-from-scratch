import torch
from torch import nn

from src.dataset import get_dataloaders
from src.model import TransformerClassifier
from src.train import train_one_epoch
from src.evaluate import evaluate
from src.training_state import (
    EarlyStopping,
    StopReason,
    TrainingState,
)

from src.checkpoint import (
    save_best_model, 
    save_last_checkpoint, 
    load_last_checkpoint,
)

from src.config import (
    VOCAB_SIZE,
    MAX_LEN,
    NUM_CLASSES,
    D_MODEL,
    NUM_HEADS,
    D_FF,
    NUM_LAYERS,
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    EARLY_STOPPING_PATIENCE,
)

from src.paths import (
    BEST_MODEL_FILE,
    LAST_CHECKPOINT_FILE,
    HISTORY_FILE,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader, vocab = get_dataloaders(
        batch_size=BATCH_SIZE,
        max_len=MAX_LEN,
        max_vocab_size=VOCAB_SIZE
    )

    model = TransformerClassifier(
        vocab_size=len(vocab),
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        max_len=MAX_LEN
    )

    # if torch.cuda.device_count() > 1:
    #     print(f"Using {torch.cuda.device_count()} GPUs")
    #     model = nn.DataParallel(model)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    training_state = load_last_checkpoint(
        model=model,
        optimizer=optimizer,
        file_path=LAST_CHECKPOINT_FILE,
        device=device,
    )

    if training_state is None:
        training_state = TrainingState(
            early_stopping=EarlyStopping(
                patience=EARLY_STOPPING_PATIENCE,
            )
        )
        print("Starting Training from Scratch")
    
    elif training_state.stop_reason == StopReason.EARLY_STOPPING:
        print("Traininig previously stopped becuase of early stopping.")
        print("Reset early stopping or change the configuration before continuing.")
        return
    
    elif (
        training_state.stop_reason == StopReason.MAX_EPOCHS
        and training_state.epoch >= NUM_EPOCHS
    ):
        print(f"Training has already completed {training_state.epoch} epochs.")
        print("Increase NUM_EPOCHS to continue traininig.")
        return
    
    try:
        for epoch in range(training_state.epoch, NUM_EPOCHS):
            print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            test_loss, test_acc = evaluate(
                model, test_loader, criterion, device
            )

            update_result = training_state.update(
                epoch=epoch + 1,
                train_loss=train_loss,
                train_acc=train_acc,
                test_loss=test_loss,
                test_acc=test_acc
            )
            if update_result.save_best:
                save_best_model(
                    model=model, 
                    file_path=BEST_MODEL_FILE,
                )
                print("Best Model Updated")

            save_last_checkpoint(
                model=model,
                optimizer=optimizer,
                training_state=training_state,
                file_path=LAST_CHECKPOINT_FILE,
            )
            
            training_state.history.save_csv(
                HISTORY_FILE
            )

            print(
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Test Loss: {test_loss:.4f} | "
                f"Test Acc: {test_acc:.4f}"
            )
            if update_result.should_stop:
                print("Early stopping triggered.")
                break

        else:
            training_state.mark_max_epochs_reached()

            save_last_checkpoint(
                model=model,
                optimizer=optimizer,
                training_state=training_state,
                file_path=LAST_CHECKPOINT_FILE,
            )
    except KeyboardInterrupt:
        print("\nTraining interupted by user.")

        training_state.mark_interrupted()

        save_last_checkpoint(
            model=model,
            optimizer=optimizer,
            training_state=training_state,
            file_path=LAST_CHECKPOINT_FILE,
        )

        training_state.history.save_csv(HISTORY_FILE)

        print("Interupted training state saved.")
            
            
if __name__ == "__main__":
    main()