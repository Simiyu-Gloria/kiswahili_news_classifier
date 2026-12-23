"""
STEP 6b - ROBUSTNESS CHECKS (how sure are the RQ1-RQ3 answers?)
Project : Kiswahili News Topic Classification

Run AFTER 05_evaluate.py:
    python 06_robustness.py        (no GPU needed - about 3 minutes)

Why this script exists:
  The 2026 test set is small (70 articles, 34 BBC + 36 Taifa Leo), so a
  difference between two scores can easily be luck. This script adds two
  checks to the results of 05_evaluate.py:

  1. Bootstrap confidence intervals (95%)
     We draw 2,000 new test sets by picking articles at random WITH
     replacement from the real test set, re-score the models on each one,
     and keep the middle 95% of the scores. A wide interval = an uncertain
     result. If the interval of a DIFFERENCE contains 0, the difference
     is not reliable.
     Scores are always the mean over the 3 seeds of each model, exactly as
     in 05_evaluate.py.

  2. Label check (52 articles)
     Every model is re-scored only on the 2026 articles where the two fully
     independent annotators gave the same label. If the
     scores stay similar, the conclusions do not depend on that sheet.

Outputs (results/):
    robustness_bootstrap.csv     95% intervals for scores and differences
    robustness_label_check.csv   scores on the 52 agreed articles
"""

import numpy as np
import pandas as pd

import config
import utils

N_BOOT = 2000                 # number of bootstrap resamples
MODELS = ["afroxlmr", "xlmr"]
NAMES = {"afroxlmr": "AfroXLMR-base", "xlmr": "XLM-R-base"}


# ---------------------------------------------------------------
# 1. Load the saved predictions (3 seeds per model)
# ---------------------------------------------------------------
def load_preds(model, test_set):
    """Predictions of the 3 seeds of one model on one test set, in the same
    article order, as one table: label + pred_42 + pred_123 + pred_2026."""
    table = None
    for seed in config.SEEDS:
        df = pd.read_csv(config.RUNS_DIR / f"{model}_seed{seed}_{test_set}.csv")
        if table is None:
            keep = [c for c in ["id", "label", "source_group"] if c in df.columns]
            table = df[keep].copy()   # MasakhaNEWS files have no id or outlet column
        table[f"pred_{seed}"] = df["pred"].values
    return table


def mean_macro_f1(table, rows):
    """Macro-F1 averaged over the 3 seeds, using only the given rows.
    utils.compute_metrics is the same scoring function as every other script
    (macro-F1 over the topics present in the test set)."""
    y = table["label"].values[rows]
    scores = [utils.compute_metrics(y, table[f"pred_{s}"].values[rows])["macro_f1"]
              for s in config.SEEDS]
    return float(np.mean(scores))


# ---------------------------------------------------------------
# 2. Bootstrap confidence intervals
# ---------------------------------------------------------------
rng = np.random.default_rng(config.SEED)   # fixed seed -> same intervals every run
boot_rows = []

# (a) AfroXLMR minus XLM-R on each test set (RQ3)
# (b) each model's own score on each test set (used for RQ1 / RQ2)
test_parts = {
    "MasakhaNEWS test": ("masakhanews_test", None),
    "2026 - all": ("2026_all", None),
    "2026 - BBC Swahili": ("2026_all", "same_source_bbc"),
    "2026 - Taifa Leo": ("2026_all", "new_source_local"),
}

for part_name, (test_set, group) in test_parts.items():
    afro = load_preds("afroxlmr", test_set)
    xlmr = load_preds("xlmr", test_set)
    rows = np.arange(len(afro)) if group is None else np.where(afro["source_group"] == group)[0]

    observed = {"afroxlmr": mean_macro_f1(afro, rows), "xlmr": mean_macro_f1(xlmr, rows)}
    boot = {"afroxlmr": [], "xlmr": [], "diff": []}
    for _ in range(N_BOOT):
        sample = rng.choice(rows, size=len(rows), replace=True)
        a = mean_macro_f1(afro, sample)
        x = mean_macro_f1(xlmr, sample)
        boot["afroxlmr"].append(a)
        boot["xlmr"].append(x)
        boot["diff"].append(a - x)

    for key, label in [("afroxlmr", "AfroXLMR-base macro-F1"),
                       ("xlmr", "XLM-R-base macro-F1"),
                       ("diff", "AfroXLMR minus XLM-R")]:
        obs = observed["afroxlmr"] - observed["xlmr"] if key == "diff" else observed[key]
        low, high = np.percentile(boot[key], [2.5, 97.5])
        boot_rows.append({"test_set": part_name, "n_articles": len(rows), "measure": label,
                          "observed": round(obs, 3), "ci95_low": round(low, 3), "ci95_high": round(high, 3)})
    print(f"bootstrap done: {part_name}")

boot_df = pd.DataFrame(boot_rows)
boot_df.to_csv(config.RESULTS_DIR / "robustness_bootstrap.csv", index=False)
print("\n=== 95% bootstrap intervals (2,000 resamples, mean of 3 seeds) ===")
print(boot_df.to_string(index=False))


# ---------------------------------------------------------------
# 3. Label check
# ---------------------------------------------------------------
def read_sheet(name):
    # one sheet was saved from Excel in a Windows encoding, so read leniently;
    # only the id and label columns are used
    df = pd.read_csv(config.DATA_DIR / "annotation" / f"labels_{name}.csv",
                     dtype=str, keep_default_na=False, encoding_errors="replace")
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    return df[["id", "label"]].rename(columns={"label": name})

sheets = read_sheet("gloria").merge(read_sheet("sam"), on="id")
agreed_ids = set(sheets.loc[sheets["gloria"].str.strip() == sheets["sam"].str.strip(), "id"])

check_rows = []
for model in MODELS:
    table = load_preds(model, "2026_all")
    all_rows = np.arange(len(table))
    agreed = np.where(table["id"].isin(agreed_ids))[0]
    for part_name, group in [("2026 - all", None), ("2026 - BBC Swahili", "same_source_bbc"),
                             ("2026 - Taifa Leo", "new_source_local")]:
        full = all_rows if group is None else np.where(table["source_group"] == group)[0]
        sub = np.intersect1d(full, agreed)
        check_rows.append({"model": NAMES[model], "test_set": part_name,
                           "macro_f1_all_articles": round(mean_macro_f1(table, full), 3),
                           "n_agreed": len(sub),
                           "macro_f1_agreed_only": round(mean_macro_f1(table, sub), 3)})

check_df = pd.DataFrame(check_rows)
check_df.to_csv(config.RESULTS_DIR / "robustness_label_check.csv", index=False)
print(f"\n=== Label check: {len(agreed_ids & set(load_preds('xlmr', '2026_all')['id']))} ===")
print(check_df.to_string(index=False))
print("\nDone. Saved results/robustness_bootstrap.csv and results/robustness_label_check.csv")
