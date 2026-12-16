"""
STEP 1 - DATA COLLECTION AND PREPARATION
Project : Kiswahili News Topic Classification
Dataset : MasakhaNEWS (Swahili subset) - Adelani et al. (2023)
Source  : https://github.com/masakhane-io/masakhane-news

What this script does:
  1. Downloads the original Swahili train / dev / test files
  2. Saves the original (raw) copies in data/raw/
  3. Checks for missing values, duplicates and overlap between splits
  4. Cleans the text and joins headline + body into one input
  5. Turns the topic names into numbers (labels)
  6. Saves the processed files in data/processed/
  7. Saves a chart of how many articles each topic has

Run:  python 01_data_preparation.py
"""

import os
import re
import json
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------
# 1. Create the project folders
# ---------------------------------------------------------------
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("results", exist_ok=True)


# ---------------------------------------------------------------
# 2. Download the original data (tab-separated files)
# ---------------------------------------------------------------
BASE_URL = "https://raw.githubusercontent.com/masakhane-io/masakhane-news/main/data/swa/"

train_raw = pd.read_csv(BASE_URL + "train.tsv", sep="\t")
dev_raw = pd.read_csv(BASE_URL + "dev.tsv", sep="\t")
test_raw = pd.read_csv(BASE_URL + "test.tsv", sep="\t")

# keep an untouched copy of the original data
train_raw.to_csv("data/raw/swa_train_raw.csv", index=False)
dev_raw.to_csv("data/raw/swa_dev_raw.csv", index=False)
test_raw.to_csv("data/raw/swa_test_raw.csv", index=False)

print("Columns:", list(train_raw.columns))
print("Train size:", len(train_raw))
print("Dev size  :", len(dev_raw))
print("Test size :", len(test_raw))


# ---------------------------------------------------------------
# 3. Data quality checks
# ---------------------------------------------------------------
print("\nMissing values in train:\n", train_raw.isna().sum())
print("\nDuplicate articles in train:", train_raw.duplicated(subset=["text"]).sum())

# overlap = the same article in two splits (this would inflate test scores)
print("Train/Test overlap:", test_raw["text"].isin(train_raw["text"]).sum())
print("Train/Dev overlap :", dev_raw["text"].isin(train_raw["text"]).sum())


# ---------------------------------------------------------------
# 4. Cleaning
# ---------------------------------------------------------------
# Light cleaning only. We do NOT remove stopwords or lowercase here,
# because the transformer model (AfroXLMR) was pre-trained on normal text.
# The TF-IDF baseline will lowercase the text by itself.
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove web links
    text = re.sub(r"\s+", " ", text)               # remove extra spaces / new lines
    return text.strip()


# remove empty rows and duplicates
train_raw = train_raw.dropna(subset=["text", "category"]).drop_duplicates(subset=["text"])
dev_raw = dev_raw.dropna(subset=["text", "category"]).drop_duplicates(subset=["text"])
test_raw = test_raw.dropna(subset=["text", "category"]).drop_duplicates(subset=["text"])

# join headline and body: "Headline. Body text..."
train_raw["text_clean"] = (train_raw["headline"].apply(clean_text) + ". " + train_raw["text"].apply(clean_text))
dev_raw["text_clean"] = (dev_raw["headline"].apply(clean_text) + ". " + dev_raw["text"].apply(clean_text))
test_raw["text_clean"] = (test_raw["headline"].apply(clean_text) + ". " + test_raw["text"].apply(clean_text))


# ---------------------------------------------------------------
# 5. Convert topic names to numbers
# ---------------------------------------------------------------
label_names = sorted(train_raw["category"].unique())
label2id = {name: i for i, name in enumerate(label_names)}
id2label = {i: name for i, name in enumerate(label_names)}
print("\nLabels:", label2id)

train_raw["label"] = train_raw["category"].map(label2id)
dev_raw["label"] = dev_raw["category"].map(label2id)
test_raw["label"] = test_raw["category"].map(label2id)

with open("data/processed/label_map.json", "w") as f:
    json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)


# ---------------------------------------------------------------
# 6. Save the processed data (only the columns we need)
# ---------------------------------------------------------------
train = train_raw[["text_clean", "label", "category"]].rename(columns={"text_clean": "text", "category": "label_name"})
dev = dev_raw[["text_clean", "label", "category"]].rename(columns={"text_clean": "text", "category": "label_name"})
test = test_raw[["text_clean", "label", "category"]].rename(columns={"text_clean": "text", "category": "label_name"})

train.to_csv("data/processed/train.csv", index=False)
dev.to_csv("data/processed/validation.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)


# ---------------------------------------------------------------
# 7. Summary + chart of topic distribution
# ---------------------------------------------------------------
print("\nArticles per topic (train):\n", train["label_name"].value_counts())

word_counts = train["text"].str.split().str.len()
print("\nWords per article (train): mean =", round(word_counts.mean()),
      "| median =", round(word_counts.median()), "| max =", word_counts.max())

counts = train["label_name"].value_counts()
plt.figure(figsize=(8, 4))
plt.bar(counts.index, counts.values, color="steelblue")
plt.title("Number of training articles per topic (MasakhaNEWS - Swahili)")
plt.xlabel("Topic")
plt.ylabel("Number of articles")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("results/class_distribution.png", dpi=150)

print("\nDone. Processed files saved in data/processed/")
