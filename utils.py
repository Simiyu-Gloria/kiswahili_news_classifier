"""
utils.py - SHARED HELPER FUNCTIONS
Functions used by several scripts. Keeping one copy of each guarantees
that training data, the 2026 test set and the demo app are all processed
in exactly the same way.
"""

import re
import random

import numpy as np

import config


def clean_text(text):
    """Light cleaning for one piece of text (moved here from
    01_data_preparation.py so every script uses the identical version).

    We deliberately do NOT lowercase or remove stopwords: the transformer
    models were pre-trained on normal text with capitals and function words.
    """
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove web links
    text = re.sub(r"\s+", " ", text)               # collapse spaces / new lines
    return text.strip()


def build_input(headline, body):
    """Join a headline and article body into the single model input:
    'Headline. Body text...'  The headline goes first because it is the
    most topic-revealing part and is never cut off by truncation."""
    return clean_text(headline) + ". " + clean_text(body)


def set_seed(seed=config.SEED):
    """Fix all random number generators so results can be reproduced."""
    random.seed(seed)       # Python's built-in random
    np.random.seed(seed)    # numpy (used by scikit-learn)
    try:
        import torch        # only needed later, for fine-tuning
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass                # torch not installed - fine for the baselines


def ensure_dirs():
    """Create the project folders if they don't exist yet."""
    for folder in [config.RAW_DIR, config.PROCESSED_DIR,
                   config.RESULTS_DIR, config.DOCS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
