from pathlib import Path

# Project paths
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models_saved"
MODELS_DIR.mkdir(exist_ok=True)

# Training defaults
RANDOM_SEED = 42
BATCH_SIZE = 32
NUM_WORKERS = 4
MAX_SEQ_LEN = 128
DEVICE = "cuda" if __import__('torch').cuda.is_available() else "cpu"

# BERT settings
BERT_MODEL_NAME = "distilbert-base-uncased"
EPOCHS = 3
LR = 2e-5
