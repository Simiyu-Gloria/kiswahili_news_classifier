# Kiswahili News Topic Classification (MIT 8331 NLP Mini Project 2026)

Fine-tuning an African-language pre-trained model (AfroXLMR) to automatically sort
Kiswahili news articles into 7 topics: business, entertainment, health, politics,
religion, sports and technology. The fine-tuned model is compared with classical
TF-IDF baselines and with a general multilingual model (XLM-R), and it is tested
both on the standard benchmark and on a new set of 2026 Kiswahili articles that we
collected and labelled ourselves.

## Dataset
- **Training / benchmark data:** MasakhaNEWS, Swahili subset (Adelani et al., 2023).
  Source: https://github.com/masakhane-io/masakhane-news
  Train 1,658 | Validation 237 | Test 476 articles.
- **2026 test set (in progress):** recent Kiswahili articles from East African outlets,
  labelled by the group. See `docs/` once added.

## Project structure
```
config.py                 central settings: paths, label order, seeds, model names
utils.py                  shared helpers: text cleaning, seeding, folder creation
01_data_preparation.py    download, check, clean and save the MasakhaNEWS data
02_baseline_tfidf.py      classical baselines: TF-IDF + Naive Bayes / Logistic Regression
data/raw/                 original downloaded data (untouched)
data/processed/           cleaned train / validation / test CSV files + label_map.json
results/                  charts, metrics, predictions and saved baseline models
docs/                     problem statement and annotation guidelines (coming)
```

## Installation
Requires **Python 3.10 - 3.13** (developed on 3.13).

```bash
python -m venv venv

# activate the virtual environment - pick the line for your terminal:
source venv/Scripts/activate      # Windows, Git Bash
venv\Scripts\activate             # Windows, Command Prompt / PowerShell
source venv/bin/activate          # Linux / macOS

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Tip (Windows, Git Bash): always use `python -m pip ...` rather than plain `pip ...`;
the plain `pip` shortcut can fail with "Permission denied".

## How to run
Run the scripts in order from the project root:

```bash
python 01_data_preparation.py   # creates data/raw, data/processed, results/class_distribution.png
python 02_baseline_tfidf.py     # creates results/baseline_metrics.csv and the confusion matrix
```

## Baseline results (MasakhaNEWS Swahili test set)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + Naive Bayes | 0.777 | 0.699 |
| TF-IDF + Logistic Regression | 0.824 | 0.791 |

(Obtained with the package versions pinned in `requirements.txt`; other
scikit-learn versions can give slightly different numbers.)

## Citation
Adelani, D. I., et al. (2023). *MasakhaNEWS: News Topic Classification for African
Languages.* IJCNLP-AACL 2023.
