import torch
from torch import nn
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from src.dataset import get_dataloaders
from src.model import TransformerClassifier
from src.train import train_one_epoch
from src.evaluate import evaluate
from src.training_state import (
    EarlyStopping,
    StopReason,
    TrainingState,
)

from src.distributed import (
    initialize_distributed,
    cleanup_distributed,
    synchronize_training_metrics,
)

from src.checkpoint import (
    save_best_model, 
    save_last_checkpoint, 
    load_last_checkpoint,
    save_experiment_config,
)

from src.paths import (
    BEST_MODEL_FILE,
    LAST_CHECKPOINT_FILE,
    HISTORY_FILE,
    HYPERPARAMETERS_FILE,
)
from src.arguments import parse_arguments

from src.config import NUM_CLASSES

def main():
    args = parse_arguments()

    try:
        context = initialize_distributed()
        device = context.device
        if context.is_main_process:
            save_experiment_config(
                args,
                HYPERPARAMETERS_FILE,
            )
            print(f"Using device: {device}")

            if context.is_distributed:
                print(f"Using {context.world_size} distributed processes.")

        train_loader, test_loader, vocab, train_sampler = get_dataloaders(
            batch_size=args.batch_size,
            max_len=args.max_len,
            max_vocab_size=args.vocab_size,
            context=context,
        )

        model = TransformerClassifier(
            vocab_size=len(vocab),
            d_model=args.d_model,
            num_heads=args.num_heads,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            num_classes=NUM_CLASSES,
            max_len=args.max_len,
            dropout=args.dropout,
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

        training_state = load_last_checkpoint(
            model=model,
            optimizer=optimizer,
            file_path=LAST_CHECKPOINT_FILE,
            device=device,
        )

        if training_state is None:
            training_state = TrainingState(
                early_stopping=EarlyStopping(
                    patience=args.early_stopping_patience,
                )
            )
            if context.is_main_process:
                print("Starting Training from Scratch")
        
        elif training_state.stop_reason == StopReason.EARLY_STOPPING:
            if context.is_main_process:
                print("Traininig previously stopped becuase of early stopping.")
                print("Reset early stopping or change the configuration before continuing.")
            return
        
        elif (
            training_state.stop_reason == StopReason.MAX_EPOCHS
            and training_state.epoch >= args.num_epochs
        ):
            if context.is_main_process:
                print(f"Training has already completed {training_state.epoch} epochs.")
                print("Increase NUM_EPOCHS to continue traininig.")
            return
        
        if context.is_distributed:
            model = DDP(
                model,
                device_ids=[context.local_rank],
            )
            model_for_checkpoint = model.module
        else:
            model_for_checkpoint = model
    
        for epoch in range(training_state.epoch, args.num_epochs):

            if context.is_main_process:
                print(
                    f"\nEpoch {epoch + 1}/{args.num_epochs}",
                    flush=True,
                    )


            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            total_loss, correct, total = train_one_epoch(
                model=model, 
                dataloader=train_loader, 
                criterion=criterion, 
                optimizer=optimizer, 
                device=device,
            )

            train_loss, train_acc = synchronize_training_metrics(
                total_loss=total_loss,
                correct=correct,
                total=total,
                context=context,
            )

            should_stop = False

            if context.is_main_process:
                test_loss, test_acc = evaluate(
                    model=model_for_checkpoint, 
                    dataloader=test_loader, 
                    criterion=criterion, 
                    device=device,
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
                        model=model_for_checkpoint, 
                        file_path=BEST_MODEL_FILE,
                    )
                    print("Best Model Updated")

                save_last_checkpoint(
                    model=model_for_checkpoint,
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
                    f"Test Acc: {test_acc:.4f}",
                    flush=True,
                )

                should_stop = update_result.should_stop

                if should_stop:
                    print(
                        "Early stopping triggered.",
                        flush=True,
                    )

            stop_tensor = torch.tensor(
                [int(should_stop)],
                device=device,
            )

            if context.is_distributed:
                dist.broadcast(
                    stop_tensor,
                    src=0,
                )

            should_stop = bool(stop_tensor.item())

            if should_stop:
                break

        else:
            
            if context.is_main_process:
                training_state.mark_max_epochs_reached()

                save_last_checkpoint(
                    model=model_for_checkpoint,
                    optimizer=optimizer,
                    training_state=training_state,
                    file_path=LAST_CHECKPOINT_FILE,
                )

                print(
                    "\nTrining completed: maximum number of epochs reached.",
                    flush=True,
                )

    except KeyboardInterrupt:

        if (
            "context" in locals()
            and "training_state" in locals()
            and "model_for_checkpoint" in locals()
            and "optimizer" in locals()
        ):
            training_state.mark_interrupted()
            if context.is_main_process:
                print("\nTraining interupted by user.")
                save_last_checkpoint(
                    model=model_for_checkpoint,
                    optimizer=optimizer,
                    training_state=training_state,
                    file_path=LAST_CHECKPOINT_FILE,
                )

                training_state.history.save_csv(HISTORY_FILE)

                print("Interupted training state saved.")
            
    finally:
        cleanup_distributed()
          
if __name__ == "__main__":
    main()