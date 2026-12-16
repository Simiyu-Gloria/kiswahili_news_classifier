# Kiswahili News Topic Classification (MIT 8331 NLP Mini Project 2026)

Fine-tuning an African-language pre-trained model (AfroXLMR) to automatically sort
Kiswahili news articles into 7 topics: business, entertainment, health, politics,
religion, sports and technology.

## Dataset
MasakhaNEWS - Swahili subset (Adelani et al., 2023).
Source: https://github.com/masakhane-io/masakhane-news
Train 1,658 | Validation 237 | Test 476 articles.

## Project structure
```
data/raw/            original downloaded data
data/processed/      cleaned train / validation / test CSV files + label_map.json
results/             charts, metrics and evaluation outputs
01_data_preparation.py   download, check, clean and save the data
02_baseline_tfidf.py     classical baselines: TF-IDF + Naive Bayes / Logistic Regression
```

## Installation
```
python -m venv venv
venv\Scripts\activate          
pip install -r requirements.txt
```

## How to run
```
python 01_data_preparation.py
python 02_baseline_tfidf.py
```
