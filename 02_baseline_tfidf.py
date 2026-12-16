"""
STEP 2 - BASELINE MODELS (Classical NLP, Lectures 3-4: Bag-of-Words)
Project : Kiswahili News Topic Classification

Why a baseline?
  To show the fine-tuned transformer is really better, we first build
  simple classical models and record their scores. The fine-tuned
  AfroXLMR model will later be compared against these numbers.

Models:
  1. TF-IDF + Multinomial Naive Bayes
  2. TF-IDF + Logistic Regression

Run:  python 02_baseline_tfidf.py
"""

import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)


# ---------------------------------------------------------------
# 1. Load the processed data from Step 1
# ---------------------------------------------------------------
train = pd.read_csv("data/processed/train.csv")
dev = pd.read_csv("data/processed/validation.csv")
test = pd.read_csv("data/processed/test.csv")

with open("data/processed/label_map.json") as f:
    label_map = json.load(f)
label_names = [label_map["id2label"][str(i)] for i in range(len(label_map["id2label"]))]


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
X_test = vectorizer.transform(test["text"])

y_train = train["label"]
y_dev = dev["label"]
y_test = test["label"]

print("Vocabulary size:", len(vectorizer.vocabulary_))


# ---------------------------------------------------------------
# 3. Model 1: Naive Bayes
# ---------------------------------------------------------------
nb_model = MultinomialNB(alpha=0.1)
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)

nb_results = {
    "model": "TF-IDF + Naive Bayes",
    "val_macro_f1": round(f1_score(y_dev, nb_model.predict(X_dev), average="macro"), 4),
    "test_accuracy": round(accuracy_score(y_test, nb_pred), 4),
    "test_macro_precision": round(precision_score(y_test, nb_pred, average="macro"), 4),
    "test_macro_recall": round(recall_score(y_test, nb_pred, average="macro"), 4),
    "test_macro_f1": round(f1_score(y_test, nb_pred, average="macro"), 4),
}
print("\n=== Naive Bayes (test set) ===")
print(classification_report(y_test, nb_pred, target_names=label_names, digits=3))


# ---------------------------------------------------------------
# 4. Model 2: Logistic Regression
# ---------------------------------------------------------------
# class_weight="balanced" gives small topics (e.g. entertainment, 68 articles)
# more importance, so the model does not just favour the big topics.
lr_model = LogisticRegression(max_iter=2000, C=10, class_weight="balanced")
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

lr_results = {
    "model": "TF-IDF + Logistic Regression",
    "val_macro_f1": round(f1_score(y_dev, lr_model.predict(X_dev), average="macro"), 4),
    "test_accuracy": round(accuracy_score(y_test, lr_pred), 4),
    "test_macro_precision": round(precision_score(y_test, lr_pred, average="macro"), 4),
    "test_macro_recall": round(recall_score(y_test, lr_pred, average="macro"), 4),
    "test_macro_f1": round(f1_score(y_test, lr_pred, average="macro"), 4),
}
print("\n=== Logistic Regression (test set) ===")
print(classification_report(y_test, lr_pred, target_names=label_names, digits=3))


# ---------------------------------------------------------------
# 5. Save the results (used later for the comparison table / chart)
# ---------------------------------------------------------------
results = pd.DataFrame([nb_results, lr_results])
results.to_csv("results/baseline_metrics.csv", index=False)
print("\nSummary:\n", results.to_string(index=False))

# save each test prediction so we can study the mistakes later
test_out = test[["text", "label_name"]].copy()
test_out["nb_pred"] = [label_names[i] for i in nb_pred]
test_out["lr_pred"] = [label_names[i] for i in lr_pred]
test_out.to_csv("results/baseline_test_predictions.csv", index=False)


# ---------------------------------------------------------------
# 6. Confusion matrix for the best baseline (Logistic Regression)
# ---------------------------------------------------------------
cm = confusion_matrix(y_test, lr_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=label_names)
fig, ax = plt.subplots(figsize=(7, 6))
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
plt.title("Confusion matrix - TF-IDF + Logistic Regression (test set)")
plt.tight_layout()
plt.savefig("results/confusion_matrix_baseline_lr.png", dpi=150)


# ---------------------------------------------------------------
# 7. Save the baseline model (small file, fine for GitHub)
# ---------------------------------------------------------------
joblib.dump(vectorizer, "results/baseline_tfidf_vectorizer.joblib")
joblib.dump(lr_model, "results/baseline_lr_model.joblib")

print("\nDone. Results saved in results/")
