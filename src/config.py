"""
Configuration file for the Transformer Text Classifier.

This file contains all project hyperparameters and settings.
Changing a value here automatically affects the whole project.
"""


# ==========================================================
# Dataset Configuration
# ==========================================================

# Maximum number of tokens in each input sequence.
# Longer sequences are truncated.
# Shorter sequences are padded.
MAX_LEN = 128

# Number of samples processed together in one forward/backward pass.
# Larger batch sizes train faster but require more GPU memory.
BATCH_SIZE = 32


# ==========================================================
# Model Configuration
# ==========================================================

# Vocabulary size produced by the tokenizer.
# Every token ID is between 0 and VOCAB_SIZE-1.
VOCAB_SIZE = 30000

# Dimension of each token embedding.
# Every token is represented by a vector of this length.
D_MODEL = 512

# Number of attention heads.
# D_MODEL must be divisible by NUM_HEADS.
NUM_HEADS = 8

# Dimension of each attention head.
# Calculated automatically from D_MODEL and NUM_HEADS.
HEAD_DIM = D_MODEL // NUM_HEADS

# Number of stacked Transformer Encoder layers.
NUM_LAYERS = 2

# Hidden dimension inside the Feed Forward Network (FFN).
# Typically 4 × D_MODEL in the original Transformer.
D_FF = 2048

# Number of output classes.
# AG News has:
#   0 -> World
#   1 -> Sports
#   2 -> Business
#   3 -> Sci/Tech
NUM_CLASSES = 4

# Droupout setting 
DROPOUT = 0.1

# ==========================================================
# Training Configuration
# ==========================================================

# Learning rate used by the Adam optimizer.
LEARNING_RATE = 1e-4

# Number of complete passes through the training dataset.
NUM_EPOCHS = 5

# Patience considered for early stopping.
EARLY_STOPPING_PATIENCE = 5