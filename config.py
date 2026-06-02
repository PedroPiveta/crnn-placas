import os

# --- Dataset Paths ---
BASE_DIR = "./captcha_data"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")
TEST_DIR = os.path.join(BASE_DIR, "test")

# --- Hyperparameters ---
MAX_DIGITS = 5                  # Maximum number of digits in a sequence
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 10

# --- Model Settings ---
# 10 digits (0-9) + 1 CTC Blank Token (Index 0) = 11 classes
NUM_CLASSES = 11      

# Set to True to save N visual examples during validation
SAVE_DEBUG_IMAGES = True  
DEBUG_SAMPLES_PER_EPOCH = 3
DEBUG_OUTPUT_DIR = "./debug_outputs"