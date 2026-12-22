"""
STEP 6 - EVALUATION AND ERROR ANALYSIS (answers RQ1 - RQ3)
Project : Kiswahili News Topic Classification

Run AFTER fine-tuning (Phase 5), once results/runs/ is in the repo:
    python 05_evaluate.py          (no GPU needed - takes a few seconds)

What it does:
  1. Re-scores every fine-tuning run from its saved predictions, on
     MasakhaNEWS test, the whole 2026 set, and the two 2026 halves
     (BBC = same source as training, Taifa Leo = new local source)
  2. Averages the 3 seeds per model -> mean +/- standard deviation
  3. Puts the fine-tuned models next to the TF-IDF baselines
  4. Answers the research questions with numbers:
       RQ1 time drift  : MasakhaNEWS test  vs 2026 BBC        (same source, newer)
       RQ2 source shift: 2026 BBC          vs 2026 Taifa Leo  (same time, new source)
       RQ3 pre-training: AfroXLMR          vs XLM-R           (same everything else)
  5. Charts, per-topic scores and confusion matrices for the best model
  6. Error analysis: every 2026 article the best model got wrong, with what
     each human annotator chose - were the model's mistakes on articles that
     humans also found ambiguous?

Outputs (results/):
    final_results.csv              main results table (for the paper)
    research_questions.csv         RQ1-RQ3 differences
    comparison_macro_f1.png        main results chart
    per_class_f1_best_model.csv    F1 per topic, best model
    confusion_matrix_best_<test>.png
    error_analysis_2026.csv        every 2026 mistake, with annotator labels
    error_analysis_masakhanews.csv most common confusions on MasakhaNEWS
"""

import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_fscore_support

import config
import utils

RUNS = config.RUNS_DIR
OUT = config.RESULTS_DIR

# readable names for tables and charts, in a FIXED order (also the colour order)
DISPLAY = {"TF-IDF + Naive Bayes": "TF-IDF + Naive Bayes",
           "TF-IDF + Logistic Regression": "TF-IDF + Logistic Regression",
           "xlmr": "XLM-R-base (fine-tuned)",
           "afroxlmr": "AfroXLMR-base (fine-tuned)"}
TEST_SETS = {"masakhanews_test": "MasakhaNEWS test",
             "2026_same_source_bbc": "2026 - BBC Swahili",
             "2026_new_source_local": "2026 - Taifa Leo",
             "2026_all": "2026 - all"}
# validated categorical palette (dataviz skill, light mode), slots 1-4
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]

if not (RUNS / "run_metrics.csv").exists():
    raise SystemExit("No fine-tuning results found in results/runs/ - run Phase 5 "
                     "(notebooks/04_finetune_colab.ipynb) and commit results/runs/ first.")


# ---------------------------------------------------------------
# 1. Re-score every run from its prediction files
# ---------------------------------------------------------------
pattern = re.compile(r"^(?P<model>[a-z]+)_seed(?P<seed>\d+)_(?P<test>.+)\.csv$")
rows, predictions = [], {}
for path in sorted(RUNS.glob("*_seed*_*.csv")):
    m = pattern.match(path.name)
    if not m:
        continue
    model, seed, test = m["model"], int(m["seed"]), m["test"]
    df = pd.read_csv(path)
    predictions[(model, seed, test)] = df
    parts = {test: df}
    if test == "2026_all":            # also score the BBC / Taifa Leo halves
        parts.update({f"2026_{g}": part for g, part in df.groupby("source_group")})
    for name, part in parts.items():
        rows.append({"model": model, "seed": seed, "test_set": name,
                     **utils.compute_metrics(part["label"], part["pred"])})
per_run = pd.DataFrame(rows)

# mean and standard deviation over the seeds
agg = (per_run.groupby(["model", "test_set"])
       .agg(n=("n", "first"), runs=("seed", "nunique"),
            macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
            accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
            weighted_f1_mean=("weighted_f1", "mean"))
       .reset_index())


# ---------------------------------------------------------------
# 2. Add the baselines (deterministic: one run, no std)
# ---------------------------------------------------------------
base = pd.read_csv(OUT / "baseline_metrics.csv")
base = pd.DataFrame({"model": base["model"], "test_set": base["test_set"],
                     "n": base["n"], "runs": 1,
                     "macro_f1_mean": base["macro_f1"], "macro_f1_std": np.nan,
                     "accuracy_mean": base["accuracy"], "accuracy_std": np.nan,
                     "weighted_f1_mean": base["weighted_f1"]})
results = pd.concat([base, agg], ignore_index=True)
results = results[results["test_set"].isin(TEST_SETS)]
results["model"] = pd.Categorical(results["model"], categories=list(DISPLAY), ordered=True)
results["test_set"] = pd.Categorical(results["test_set"], categories=list(TEST_SETS),
                                     ordered=True)
results = results.sort_values(["test_set", "model"])
results.insert(1, "model_name", results["model"].map(DISPLAY))
results = results.round(4)
results.to_csv(OUT / "final_results.csv", index=False)


def fmt(row):
    """'0.8812 +/- 0.0050' for fine-tuned models, '0.7905' for baselines."""
    if pd.isna(row["macro_f1_std"]):
        return f"{row['macro_f1_mean']:.4f}"
    return f"{row['macro_f1_mean']:.4f} +/- {row['macro_f1_std']:.4f}"


table = results.assign(macro_f1=results.apply(fmt, axis=1)).pivot(
    index="model_name", columns="test_set", values="macro_f1")
table = table.reindex([DISPLAY[k] for k in DISPLAY if DISPLAY[k] in table.index])
table.columns = [TEST_SETS[c] for c in table.columns]
print("=== Macro-F1 (mean +/- std over 3 seeds for fine-tuned models) ===")
print(table.to_string())


# ---------------------------------------------------------------
# 3. The research questions, as numbers
# ---------------------------------------------------------------
def score(model, test):
    hit = results[(results["model"] == model) & (results["test_set"] == test)]
    return float(hit["macro_f1_mean"].iloc[0]) if len(hit) else np.nan


rq = []
for model in DISPLAY:
    rq.append({"question": "RQ1 time drift (MasakhaNEWS test -> 2026 BBC)",
               "model": DISPLAY[model],
               "from": score(model, "masakhanews_test"),
               "to": score(model, "2026_same_source_bbc")})
    rq.append({"question": "RQ2 source shift (2026 BBC -> 2026 Taifa Leo)",
               "model": DISPLAY[model],
               "from": score(model, "2026_same_source_bbc"),
               "to": score(model, "2026_new_source_local")})
for test in TEST_SETS:
    rq.append({"question": f"RQ3 AfroXLMR vs XLM-R on {TEST_SETS[test]}",
               "model": "XLM-R -> AfroXLMR",
               "from": score("xlmr", test), "to": score("afroxlmr", test)})
rq = pd.DataFrame(rq)
rq["change"] = (rq["to"] - rq["from"]).round(4)
rq.to_csv(OUT / "research_questions.csv", index=False)
print("\n=== Research questions (macro-F1; negative change = worse) ===")
print(rq.round(4).to_string(index=False))
print("\nReading tip: a change smaller than the fine-tuned models' std "
      "(see table above) is within run-to-run noise - say so in the paper.")


# ---------------------------------------------------------------
# 4. Main chart: macro-F1 per model on each test set
# ---------------------------------------------------------------
chart_sets = ["masakhanews_test", "2026_same_source_bbc", "2026_new_source_local"]
models_present = [m for m in DISPLAY if m in set(results["model"].astype(str))]
fig, ax = plt.subplots(figsize=(9, 4.8))
width = 0.8 / len(models_present)
x = np.arange(len(chart_sets))
for i, model in enumerate(models_present):
    sub = results[results["model"] == model].set_index("test_set")
    means = [sub.loc[t, "macro_f1_mean"] if t in sub.index else np.nan for t in chart_sets]
    stds = [sub.loc[t, "macro_f1_std"] if t in sub.index else np.nan for t in chart_sets]
    pos = x - 0.4 + width * (i + 0.5)
    ax.bar(pos, means, width * 0.9, color=COLOURS[i], label=DISPLAY[model],
           edgecolor="white", linewidth=2)       # 2px white gap between bars
    stds = np.array(stds, dtype=float)
    if not np.all(np.isnan(stds)):       # baselines have no spread: no error bars
        ax.errorbar(pos, means, yerr=np.nan_to_num(stds), fmt="none",
                    ecolor="#444444", elinewidth=1, capsize=3)
    for px, mv, sd in zip(pos, means, np.nan_to_num(stds)):
        if not np.isnan(mv):             # value label just above the error bar
            ax.text(px, mv + sd + 0.015, f"{mv:.2f}", ha="center",
                    fontsize=8, color="#333333")
ax.set_xticks(x, [TEST_SETS[t] for t in chart_sets])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Macro-F1")
ax.set_title("Kiswahili news topic classification - macro-F1 by test set\n"
             "(fine-tuned models: mean of 3 seeds, bars show +/- 1 std)", fontsize=11)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper center",
          bbox_to_anchor=(0.5, -0.1), ncol=len(models_present))
plt.tight_layout()
plt.savefig(OUT / "comparison_macro_f1.png", dpi=150)
plt.close()


# ---------------------------------------------------------------
# 5. Best model: per-topic F1 and confusion matrices
# ---------------------------------------------------------------
best = json.loads((RUNS / "best_run.json").read_text())
bm, bs = best["model"], best["seed"]
print(f"\nBest model (chosen on validation): {DISPLAY[bm]}, seed {bs}")

per_class = []
for test in ["masakhanews_test", "2026_all"]:
    df = predictions.get((bm, bs, test))
    if df is None:
        continue
    present = sorted(set(df["label"]))
    p, r, f, s = precision_recall_fscore_support(df["label"], df["pred"], labels=present,
                                                 zero_division=0)
    for i, label in enumerate(present):
        per_class.append({"test_set": TEST_SETS[test], "topic": config.LABEL_NAMES[label],
                          "precision": round(p[i], 3), "recall": round(r[i], 3),
                          "f1": round(f[i], 3), "articles": int(s[i])})
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        df["label"], df["pred"], labels=list(range(len(config.LABEL_NAMES))),
        display_labels=config.LABEL_NAMES, ax=ax, cmap="Blues",
        xticks_rotation=45, colorbar=False)
    ax.set_title(f"{DISPLAY[bm]} (seed {bs}) - {TEST_SETS[test]}")
    plt.tight_layout()
    plt.savefig(OUT / f"confusion_matrix_best_{test}.png", dpi=150)
    plt.close()
per_class = pd.DataFrame(per_class)
per_class.to_csv(OUT / "per_class_f1_best_model.csv", index=False)
print("\n=== F1 per topic, best model ===")
print(per_class.pivot(index="topic", columns="test_set", values="f1").to_string())


# ---------------------------------------------------------------
# 6. Error analysis
# ---------------------------------------------------------------
def read_sheet(path):
    """Annotation sheets may be UTF-8 or Excel's cp1252 (see 02b)."""
    try:
        return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252", dtype=str, keep_default_na=False)


# 6a. 2026: every mistake + what each human annotator chose
df = predictions.get((bm, bs, "2026_all"))
if df is not None:
    wrong = df[df["label"] != df["pred"]].copy()
    articles = pd.read_csv(config.RAW_DIR / "swa_2026_collection.csv")[["id", "headline"]]
    wrong = wrong.merge(articles, on="id", how="left")
    sheets = sorted((config.DATA_DIR / "annotation").glob("labels_*.csv"))
    human = {p.stem.replace("labels_", ""): read_sheet(p).set_index("id")["label"]
             .str.strip().str.lower() for p in sheets}
    wrong["annotators"] = ["; ".join(f"{n}={h.get(i, '?')}" for n, h in human.items())
                           for i in wrong["id"]]
    wrong["humans_all_agreed"] = [len({h.get(i) for h in human.values()}) == 1
                                  for i in wrong["id"]]
    wrong = wrong.rename(columns={"label_name": "true_topic", "pred_name": "predicted"})
    cols = ["id", "outlet", "headline", "true_topic", "predicted", "confidence",
            "annotators", "humans_all_agreed", "url"]
    wrong[cols].sort_values("confidence", ascending=False).to_csv(
        OUT / "error_analysis_2026.csv", index=False)

    all_agree = {i for i in df["id"]
                 if len({h.get(i) for h in human.values()}) == 1}
    agreed = df[df["id"].isin(all_agree)]
    disputed = df[~df["id"].isin(all_agree)]
    print(f"\n=== Error analysis - 2026 ({len(wrong)} of {len(df)} wrong) ===")
    print(f"Accuracy where all annotators agreed : "
          f"{(agreed['label'] == agreed['pred']).mean():.3f} ({len(agreed)} articles)")
    if len(disputed):
        print(f"Accuracy where annotators disagreed : "
              f"{(disputed['label'] == disputed['pred']).mean():.3f} ({len(disputed)} articles)")
    print("Most common mistakes (true -> predicted):")
    print(wrong.groupby(["true_topic", "predicted"]).size()
          .sort_values(ascending=False).head(5).to_string())

# 6b. MasakhaNEWS: which topics get confused with which
df = predictions.get((bm, bs, "masakhanews_test"))
if df is not None:
    test_text = pd.read_csv(config.TEST_CSV)["text"]
    df = df.assign(text_start=test_text.str[:200].values)
    wrong = df[df["label"] != df["pred"]].rename(
        columns={"label_name": "true_topic", "pred_name": "predicted"})
    wrong[["true_topic", "predicted", "confidence", "text_start"]].sort_values(
        ["true_topic", "predicted"]).to_csv(OUT / "error_analysis_masakhanews.csv",
                                            index=False)
    print(f"\n=== Error analysis - MasakhaNEWS ({len(wrong)} of {len(df)} wrong) ===")
    print(wrong.groupby(["true_topic", "predicted"]).size()
          .sort_values(ascending=False).head(5).to_string())

print("\nDone. Tables and charts saved in results/ - see the list at the top of this file.")
