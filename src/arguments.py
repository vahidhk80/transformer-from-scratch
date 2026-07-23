import argparse
from src.config import (
    BATCH_SIZE,
    D_FF,
    D_MODEL,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    MAX_LEN,
    NUM_EPOCHS,
    NUM_HEADS,
    NUM_LAYERS,
    VOCAB_SIZE,
)
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Transformer classifier."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--d-ff",
        type=int,
        default=D_FF
    )

    parser.add_argument(
        "--d-model",
        type=int,
        default=D_MODEL,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=DROPOUT,
    )

    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=EARLY_STOPPING_PATIENCE
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=LEARNING_RATE,
    )

    parser.add_argument(
        "--max-len",
        type=int,
        default=MAX_LEN,
    )

    parser.add_argument(
        "--num-epochs",
        type=int,
        default=NUM_EPOCHS,
    )

    parser.add_argument(
        "--num-heads",
        type=int,
        default=NUM_HEADS,
    )

    parser.add_argument(
        "--num-layers",
        type=int,
        default=NUM_LAYERS,
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=VOCAB_SIZE,
    )

    args = parser.parse_args()

    if args.d_model % args.num_heads !=0:
        parser.error("--d-model must be divisable by --num-heads.")

    if not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be between 0.0 abd 1.0")

    return args