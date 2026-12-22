"""
STEP 3 - BASELINE MODELS (Classical NLP, Lectures 3-4: Bag-of-Words)
Project : Kiswahili News Topic Classification

Why a baseline?
  To show the fine-tuned transformer is really better, we first build
  simple classical models and record their scores. The fine-tuned
  AfroXLMR / XLM-R models are later compared against these numbers.

Models:
  1. TF-IDF + Multinomial Naive Bayes
  2. TF-IDF + Logistic Regression

What is new compared with the first version:
  - each model's main setting is CHOSEN on the validation set (grid search)
    instead of being picked by hand - fairer and easy to justify in the paper
  - both models are scored on TWO test sets:
      * MasakhaNEWS test  (same source and period as the training data)
      * our 2026 test set (newer articles; split into BBC = same source and
        Taifa Leo = new local source) -> answers RQ1 and RQ2
  - all scores come from utils.compute_metrics, the same function the
    transformer models use

Run:  python 02_baseline_tfidf.py
"""

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report, ConfusionMatrixDisplay

import config   # shared paths, labels and settings (see config.py)
import utils    # shared helper functions (see utils.py)

# fix random number generators so the results can be reproduced
utils.set_seed()
label_names = config.LABEL_NAMES


# ---------------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------------
train = pd.read_csv(config.TRAIN_CSV)
dev = pd.read_csv(config.VAL_CSV)

# every test set we score on: name -> dataframe
test_sets = {"masakhanews_test": pd.read_csv(config.TEST_CSV)}
if config.TEST_2026_CSV.exists():
    t2026 = pd.read_csv(config.TEST_2026_CSV)
    test_sets["2026_all"] = t2026
    # same source as training (BBC) vs new local source (Taifa Leo)
    for group, part in t2026.groupby("source_group"):
        test_sets[f"2026_{group}"] = part
else:
    print("NOTE: no 2026 test set yet - run 02b_build_2026_set.py first.")


# ---------------------------------------------------------------
# 2. Turn text into TF-IDF features (Bag-of-Words with weights)
# ---------------------------------------------------------------
# lowercase=True  -> "Simba" and "simba" become the same word
# ngram_range     -> use single words and word pairs (unigrams + bigrams)
# min_df=2        -> ignore words that appear in only one article
# max_features    -> keep the 50,000 most useful words / pairs
vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                             min_df=2, max_features=50000)
X_train = vectorizer.fit_transform(train["text"])   # learn vocabulary on TRAIN only
X_dev = vectorizer.transform(dev["text"])
print("Vocabulary size:", len(vectorizer.vocabulary_))


# ---------------------------------------------------------------
# 3. Grid search: choose each model's setting on the VALIDATION set
# ---------------------------------------------------------------
# We never look at the test sets while choosing settings - otherwise the
# test scores would be optimistic (the model would be tuned to the test).

def make_logreg(C):
    """Logistic Regression with regularisation strength C.
    Newer scikit-learn (1.10+) renamed C to alpha = 1/C (same model, same
    results); this works with both old and new versions."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1 / C, max_iter=2000, class_weight="balanced")
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced")


candidates = {
    # alpha = smoothing for words never seen with a topic (smaller = less smoothing)
    "TF-IDF + Naive Bayes": [(f"alpha={a}", MultinomialNB(alpha=a))
                             for a in [0.01, 0.05, 0.1, 0.5, 1.0]],
    # C = how closely the model may fit the training data (larger = less regularised)
    # class_weight="balanced" gives small topics (e.g. entertainment) more importance
    "TF-IDF + Logistic Regression": [(f"C={c}", make_logreg(c))
                                     for c in [0.1, 1, 10, 100]],
}

best_models, search_rows = {}, []
for model_name, options in candidates.items():
    best = None
    for setting, model in options:
        model.fit(X_train, train["label"])
        val_f1 = f1_score(dev["label"], model.predict(X_dev), average="macro")
        search_rows.append({"model": model_name, "setting": setting,
                            "val_macro_f1": round(val_f1, 4)})
        if best is None or val_f1 > best[2]:
            best = (setting, model, val_f1)
    best_models[model_name] = best
    print(f"{model_name}: best {best[0]} (validation macro-F1 {best[2]:.4f})")

pd.DataFrame(search_rows).to_csv(config.RESULTS_DIR / "baseline_grid_search.csv",
                                 index=False)


# ---------------------------------------------------------------
# 4. Score the best version of each model on every test set
# ---------------------------------------------------------------
results = []
for model_name, (setting, model, val_f1) in best_models.items():
    for test_name, test in test_sets.items():
        pred = model.predict(vectorizer.transform(test["text"]))
        results.append({"model": model_name, "setting": setting,
                         "test_set": test_name, "val_macro_f1": round(val_f1, 4),
                         **utils.compute_metrics(test["label"], pred)})
        test_sets[test_name] = test.assign(**{f"pred_{model_name}": pred})

results = pd.DataFrame(results)
results.to_csv(config.RESULTS_DIR / "baseline_metrics.csv", index=False)
print("\n=== Baseline results (macro-F1 is the main metric) ===")
print(results[["model", "test_set", "n", "accuracy", "macro_f1"]].to_string(index=False))


# ---------------------------------------------------------------
# 5. Detailed report + confusion matrix for the best baseline
# ---------------------------------------------------------------
lr_name = "TF-IDF + Logistic Regression"
for test_name in ["masakhanews_test", "2026_all"]:
    if test_name not in test_sets:
        continue
    test = test_sets[test_name]
    pred = test[f"pred_{lr_name}"]
    present = sorted(set(test["label"]) | set(pred))
    print(f"\n=== {lr_name} on {test_name} ===")
    print(classification_report(test["label"], pred, labels=present,
                                target_names=[label_names[i] for i in present],
                                digits=3, zero_division=0))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        test["label"], pred, labels=list(range(len(label_names))),
        display_labels=label_names, ax=ax, cmap="Blues",
        xticks_rotation=45, colorbar=False)
    ax.set_title(f"TF-IDF + Logistic Regression - {test_name}")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / f"confusion_matrix_baseline_lr_{test_name}.png",
                dpi=150)
    plt.close()

    # save each prediction (readable topic names) to study mistakes later
    out = test[["text", "label_name"]].copy()
    for model_name in best_models:
        out[model_name] = [label_names[i] for i in test[f"pred_{model_name}"]]
    out.to_csv(config.RESULTS_DIR / f"baseline_predictions_{test_name}.csv", index=False)


# ---------------------------------------------------------------
# 6. Save the best baseline (small file, fine for GitHub)
# ---------------------------------------------------------------
joblib.dump(vectorizer, config.RESULTS_DIR / "baseline_tfidf_vectorizer.joblib")
joblib.dump(best_models[lr_name][1], config.RESULTS_DIR / "baseline_lr_model.joblib")
print("\nDone. Results saved in results/")
