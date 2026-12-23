"""
STEP 4 - TOKEN LENGTH ANALYSIS (evidence for model and max_length choice)
Project : Kiswahili News Topic Classification

Why this script?
  Transformer models do not read words, they read TOKENS (word pieces from
  the model's tokenizer). AfroXLMR and XLM-R can read at most 512 tokens per
  article; anything longer is cut off (truncated). Before fine-tuning we need
  to know:
    1. how many tokens our Kiswahili articles become ("fertility" =
       tokens per word - lower means the tokenizer handles Kiswahili well)
    2. what share of articles would be cut off at 256 and at 512 tokens
       -> this justifies the max_length we choose for fine-tuning
    3. whether the two models' tokenizers differ at all - if they are the
       same, any performance difference between AfroXLMR and XLM-R comes
       from their PRE-TRAINING, not from how they split words (useful for RQ3)

Needs internet the first time (downloads the two tokenizers, ~5 MB each,
from Hugging Face). No GPU needed; takes about a minute.

Run:  python 03_token_analysis.py
Output:
    results/token_length_stats.csv        numbers for the concept paper
    results/token_length_distribution.png histogram for the paper / slides
"""

import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

import config

# silence the "sequence longer than 512" warning - long articles are
# exactly what we are measuring here
hf_logging.set_verbosity_error()

LIMITS = [256, 512]   # the two max_length values we compare

# ---------------------------------------------------------------
# 1. The texts to analyse (exactly what the models will be given)
# ---------------------------------------------------------------
datasets = {"MasakhaNEWS train": pd.read_csv(config.TRAIN_CSV)["text"],
            "MasakhaNEWS test": pd.read_csv(config.TEST_CSV)["text"]}
if config.TEST_2026_CSV.exists():
    datasets["2026 test"] = pd.read_csv(config.TEST_2026_CSV)["text"]

# ---------------------------------------------------------------
# 2. Count tokens per article with each model's tokenizer
# ---------------------------------------------------------------
rows, token_ids, train_lengths = [], {}, {}
for short_name, hub_name in config.MODELS.items():
    tokenizer = AutoTokenizer.from_pretrained(hub_name)
    print(f"{short_name}: {hub_name} | vocabulary size {tokenizer.vocab_size:,}")
    for data_name, texts in datasets.items():
        # input_ids = the list of token numbers for each article
        # (add_special_tokens=True counts the <s> ... </s> markers too,
        # because they also use up space in the 512 limit)
        ids = tokenizer(list(texts), add_special_tokens=True,
                        truncation=False)["input_ids"]
        n_tokens = pd.Series([len(x) for x in ids])
        n_words = texts.str.split().str.len().reset_index(drop=True)
        if data_name == "MasakhaNEWS train":
            token_ids[short_name] = ids          # kept to compare tokenizers
            train_lengths[short_name] = n_tokens
        row = {"model": short_name, "dataset": data_name,
               "articles": len(texts),
               "mean_words": round(n_words.mean()),
               "mean_tokens": round(n_tokens.mean()),
               "median_tokens": int(n_tokens.median()),
               "p90_tokens": int(n_tokens.quantile(0.9)),
               "tokens_per_word": round(n_tokens.sum() / n_words.sum(), 2)}
        for limit in LIMITS:
            # share of articles longer than the limit = articles that get cut
            row[f"pct_truncated_at_{limit}"] = round(100 * (n_tokens > limit).mean(), 1)
        rows.append(row)

stats = pd.DataFrame(rows)
stats.to_csv(config.RESULTS_DIR / "token_length_stats.csv", index=False)
print("\n=== Token length statistics ===")
print(stats.to_string(index=False))

# ---------------------------------------------------------------
# 3. Do the two tokenizers split Kiswahili differently?
# ---------------------------------------------------------------
names = list(token_ids)
same = all(a == b for a, b in zip(token_ids[names[0]], token_ids[names[1]]))
print(f"\nTokenizers of {names[0]} and {names[1]} give "
      + ("IDENTICAL tokens on the training data: any difference in results "
         "comes from pre-training, not from the vocabulary."
         if same else "DIFFERENT tokens on the training data."))

# ---------------------------------------------------------------
# 4. Histogram of article lengths with the 256 / 512 limits marked
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
for short_name, lengths in train_lengths.items():
    ax.hist(lengths.clip(upper=2000), bins=60, alpha=0.55, label=short_name)
for limit, style in zip(LIMITS, ["--", "-"]):
    ax.axvline(limit, color="black", linestyle=style, linewidth=1)
    ax.text(limit + 15, ax.get_ylim()[1] * 0.92, f"{limit} tokens", fontsize=9)
ax.set_title("Article length in tokens - MasakhaNEWS Swahili training set")
ax.set_xlabel("Tokens per article (longer than 2000 shown at 2000)")
ax.set_ylabel("Number of articles")
ax.legend()
plt.tight_layout()
plt.savefig(config.RESULTS_DIR / "token_length_distribution.png", dpi=150)

# ---------------------------------------------------------------
# 5. What this means for fine-tuning
# ---------------------------------------------------------------
train_row = stats[stats["dataset"] == "MasakhaNEWS train"].iloc[0]
print(f"\nAt 512 tokens, {train_row['pct_truncated_at_512']}% of training articles "
      f"are still cut off; at 256 tokens, {train_row['pct_truncated_at_256']}% are.")
print("Because the input starts with the headline and the opening paragraphs "
      "(the most topic-revealing parts), truncation removes mostly later detail. "
      f"We use max_length = {config.MAX_LENGTH} (config.MAX_LENGTH), the most the "
      "models can read.")
print("\nDone. Saved results/token_length_stats.csv and "
      "results/token_length_distribution.png")
