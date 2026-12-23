# Kiswahili News Topic Classification (MIT 8331 NLP Mini Project 2026)

Fine-tuning African-language pre-trained models to automatically sort Kiswahili
news articles into 7 topics: business, entertainment, health, politics, religion,
sports and technology. The fine-tuned **AfroXLMR-base** is compared with
**XLM-R-base** (same architecture, no African-language pre-training) and with
classical **TF-IDF** baselines, on the standard benchmark **and** on a new set of
2026 Kiswahili articles that we collected and labelled ourselves.

**Research questions**
- **RQ1 - time drift:** how much does performance drop on news from 2026?
- **RQ2 - source shift:** does a model trained on BBC Swahili work on a local Kenyan outlet (Taifa Leo)?
- **RQ3 - pre-training:** does AfroXLMR beat XLM-R of the same size?

Full problem statement: `docs/problem_statement.md`. Team handover and status: `docs/HANDOVER.md`.

## Data
- **Training / benchmark:** MasakhaNEWS, Swahili subset (Adelani et al., 2023),
  all from BBC Swahili. Train 1,658 | Validation 237 | Test 476 articles.
  Source: https://github.com/masakhane-io/masakhane-news
- **2026 test set (our contribution):** 70 Kiswahili articles published in 2026
  (BBC Swahili 34, Taifa Leo 36), each labelled independently by three annotators
  following `docs/annotation_guidelines.md`; Fleiss' kappa = 0.728 (substantial
  agreement); ties resolved by group discussion (`data/annotation/adjudicated.csv`).
  The article texts belong to their publishers and are included for academic use only.

## Project structure
```
config.py                 central settings: paths, labels, seeds, models, training settings
utils.py                  shared helpers: text cleaning, seeding, scoring (compute_metrics)

01_data_preparation.py    download, check, clean and save MasakhaNEWS
02a_collect_2026.py       collect 2026 articles from URLs (+ --discover, --sheets)
label_tool.py             label 2026 articles in the terminal, one at a time
02b_build_2026_set.py     annotator agreement (kappa), majority vote -> test_2026.csv
02_baseline_tfidf.py      TF-IDF + Naive Bayes / Logistic Regression, tuned on validation
03_token_analysis.py      token lengths / truncation -> model and max_length choice
04_finetune.py            fine-tune AfroXLMR and XLM-R (3 seeds each) on a GPU
notebooks/04_finetune_colab.ipynb   runs 04_finetune.py on Google Colab
notebooks/06_demo_colab.ipynb       runs the demo app on Google Colab (public link)
05_evaluate.py            final results, RQ1-RQ3, charts, error analysis
06_robustness.py          95% bootstrap intervals and label check (52 agreed articles)
app.py                    Gradio demo: paste an article -> predicted topic

data/raw/                 original data + collected 2026 articles
data/annotation/          each annotator's labels, adjudicated ties
data/processed/           train / validation / test / test_2026 CSVs (model inputs)
results/                  metrics, charts, predictions; results/runs/ = fine-tuning runs
docs/                     problem statement, annotation guidelines, handover
models/                   fine-tuned model (not in git - published on Hugging Face)
```

## Installation
Requires **Python 3.12 or newer** (developed on 3.13).

```bash
python -m venv venv

# activate the virtual environment - pick the line for your terminal:
source venv/Scripts/activate      # Windows, Git Bash
venv\Scripts\activate             # Windows, Command Prompt / PowerShell
source venv/bin/activate          # Linux / macOS

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows tips: always use `python -m pip ...` (plain `pip` can fail with "Permission
denied"), and check `which python` points into `venv/` - Anaconda's `(base)`
environment can take over; `conda config --set auto_activate_base false` fixes it.

## How to run
From the project root, in this order:

```bash
python 01_data_preparation.py   # MasakhaNEWS -> data/processed/
python 02b_build_2026_set.py    # annotations -> data/processed/test_2026.csv, kappa
python 02_baseline_tfidf.py     # baselines on both test sets (~15 s)
python 03_token_analysis.py     # token lengths (downloads 2 tokenizers, ~1 min)
# fine-tuning needs a GPU: open notebooks/04_finetune_colab.ipynb in Google Colab
python 05_evaluate.py           # after results/runs/ exists: final results + charts
python 06_robustness.py         # bootstrap intervals + label check (~3 minutes)
python app.py                   # demo at http://127.0.0.1:7860
```
(`02a_collect_2026.py` and `label_tool.py` were used to build the 2026 set; they
don't need to be re-run.)

## Results
Macro-F1 (main metric: every topic counts equally).

| Model | MasakhaNEWS test | 2026 all | 2026 BBC | 2026 Taifa Leo |
|---|---|---|---|---|
| TF-IDF + Naive Bayes | 0.755 | 0.549 | 0.532 | 0.656 |
| TF-IDF + Logistic Regression | 0.791 | 0.700 | 0.713 | 0.713 |
| XLM-R-base (fine-tuned) | 0.824 ± 0.014 | 0.757 ± 0.038 | 0.803 ± 0.060 | 0.721 ± 0.015 |
| AfroXLMR-base (fine-tuned) | 0.869 ± 0.012 | 0.731 ± 0.024 | 0.758 ± 0.037 | 0.721 ± 0.015 |

Fine-tuned models: mean ± std over 3 seeds. Best model (chosen on validation): XLM-R-base, seed 123, published at https://huggingface.co/GloriaSimiyu/kiswahili-news-classifier


Full tables: `results/final_results.csv` (all models and test sets) and `results/research_questions.csv`.

## Demo
Open in Colab: https://colab.research.google.com/github/Simiyu-Gloria/kiswahili_news_classifier/blob/main/notebooks/06_demo_colab.ipynb
Run both cells; the app opens in Colab and prints a public link. Screenshots: `docs/screenshots/`.

![Demo: a Kiswahili sports article classified as sports](docs/screenshots/demo_example_sports.png)

## Citation
Adelani, D. I., et al. (2023). *MasakhaNEWS: News Topic Classification for African
Languages.* IJCNLP-AACL 2023.
Alabi, J. O., et al. (2022). *Adapting Pre-trained Language Models to African
Languages via Multilingual Adaptive Fine-Tuning.* COLING 2022. (AfroXLMR)
Conneau, A., et al. (2020). *Unsupervised Cross-lingual Representation Learning at
Scale.* ACL 2020. (XLM-R)
