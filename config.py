"""
config.py - CENTRAL PROJECT SETTINGS
Project : Kiswahili News Topic Classification (MIT 8331 NLP Mini Project 2026)

Every script imports its paths, labels, seeds and model names from here,
so a setting only ever needs to be changed in ONE place.

Usage in another script:
    import config
    train = pd.read_csv(config.TRAIN_CSV)
"""

from pathlib import Path

# ---------------------------------------------------------------
# 1. Folder paths
# ---------------------------------------------------------------
# Path(__file__) is the location of this config.py file.
# .resolve().parent gives the folder it sits in = the project root.
# Building every path from the root means scripts work no matter
# which folder you run them from (no more "file not found" surprises).
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # untouched original data
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned data ready for models
RESULTS_DIR = PROJECT_ROOT / "results"  # metrics, charts, predictions
DOCS_DIR = PROJECT_ROOT / "docs"        # problem statement, annotation guide

# ---------------------------------------------------------------
# 2. Data source (MasakhaNEWS - Swahili subset, Adelani et al. 2023)
# ---------------------------------------------------------------
MASAKHANEWS_URL = ("https://raw.githubusercontent.com/masakhane-io/"
                   "masakhane-news/main/data/swa/")

# ---------------------------------------------------------------
# 3. Individual files
# ---------------------------------------------------------------
TRAIN_CSV = PROCESSED_DIR / "train.csv"
VAL_CSV = PROCESSED_DIR / "validation.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"            # MasakhaNEWS test set
TEST_2026_CSV = PROCESSED_DIR / "test_2026.csv"  # OUR new 2026 test set (Phase 2)
LABEL_MAP_JSON = PROCESSED_DIR / "label_map.json"

# ---------------------------------------------------------------
# 4. Labels - FIXED order
# ---------------------------------------------------------------
# The position in this list IS the label number the models learn
# (business = 0, entertainment = 1, ...). Fixing it here means the
# 2026 test set will use exactly the same numbering as the training data.
LABEL_NAMES = ["business", "entertainment", "health", "politics",
               "religion", "sports", "technology"]
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}
ID2LABEL = {i: name for i, name in enumerate(LABEL_NAMES)}

# ---------------------------------------------------------------
# 5. Reproducibility
# ---------------------------------------------------------------
# A "seed" fixes the random choices (weight initialisation, shuffling)
# so a run can be repeated and give the same result.
SEED = 42
# Fine-tuning is repeated with 3 different seeds; we report mean +/- std
# because results on a small dataset vary from run to run.
SEEDS = [42, 123, 2026]

# ---------------------------------------------------------------
# 6. Models (Hugging Face Hub names) - used from Phase 4 onwards
# ---------------------------------------------------------------
# Same architecture and size; the only difference is that AfroXLMR had
# extra pre-training on African languages. This lets us answer RQ3.
MODELS = {
    "afroxlmr": "Davlan/afro-xlmr-base",
    "xlmr": "FacebookAI/xlm-roberta-base",
}
MAX_LENGTH = 512   # max tokens per article - revisited in Phase 4

# ---------------------------------------------------------------
# 7. Fine-tuning settings (Phase 5) - used by 04_finetune.py
# ---------------------------------------------------------------
RUNS_DIR = RESULTS_DIR / "runs"        # one predictions file per model/seed/test set
BEST_MODEL_DIR = PROJECT_ROOT / "models" / "best"   # best model (not in git - too big)

EPOCHS = 5            # max passes over the training data (early stopping may end sooner)
LEARNING_RATE = 2e-5  # standard for base-size transformers; higher can make training unstable
BATCH_SIZE = 8        # articles per step - 8 x 512 tokens fits a free Colab T4 GPU
GRAD_ACCUM = 2        # add up 2 steps before updating -> behaves like batch size 16
WARMUP_RATIO = 0.1    # first 10% of steps: learning rate rises slowly from 0
WEIGHT_DECAY = 0.01   # mild regularisation against overfitting
PATIENCE = 2          # stop if validation macro-F1 doesn't improve for 2 epochs

# ---------------------------------------------------------------
# 8. Published model (Phase 7 demo) - set after fine-tuning
# ---------------------------------------------------------------
# Hugging Face Hub repo the best model is uploaded to, e.g.
# "kate-wanjiru/kiswahili-news-afroxlmr". Replace YOUR-HF-USERNAME.
HF_MODEL_ID = "YOUR-HF-USERNAME/kiswahili-news-classifier"
