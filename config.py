import os

# --- Dataset Paths ---
BASE_DIR = "./tbFcZE-RodoSol-ALPR"
SPLIT_FILE = os.path.join(BASE_DIR, "split.txt")
IMAGE_ROOT = os.path.join(BASE_DIR, "images")
TRAIN_LABELS_FILE = os.path.join(BASE_DIR, "train_labels.csv")
VAL_LABELS_FILE = os.path.join(BASE_DIR, "val_labels.csv")
TEST_LABELS_FILE = os.path.join(BASE_DIR, "test_labels.csv")

# --- Hyperparameters ---
IMAGE_HEIGHT = 28
IMAGE_WIDTH = 140
MAX_LABEL_LENGTH = 7
BATCH_SIZE = 32
EPOCHS = 50           # era 10
LEARNING_RATE = 3e-4  # era 1e-3, um pouco menor estabiliza o CTC

# --- Text Encoding ---
PLATE_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_IDX = {char: index + 1 for index, char in enumerate(PLATE_CHARSET)}
IDX_TO_CHAR = {index + 1: char for index, char in enumerate(PLATE_CHARSET)}

# --- Model Settings ---
# 36 alphanumeric characters + 1 CTC Blank Token (Index 0) = 37 classes
NUM_CLASSES = len(PLATE_CHARSET) + 1
CTC_INPUT_LENGTH = IMAGE_WIDTH // 4

# Set to True to save N visual examples during validation
SAVE_DEBUG_IMAGES = True  
DEBUG_SAMPLES_PER_EPOCH = 3
DEBUG_OUTPUT_DIR = "./debug_outputs"


TRAIN_LABELS_PRE = TRAIN_LABELS_FILE.replace(".csv", "_pre.csv")
VAL_LABELS_PRE   = VAL_LABELS_FILE.replace(".csv",   "_pre.csv")
TEST_LABELS_PRE  = TEST_LABELS_FILE.replace(".csv",  "_pre.csv")