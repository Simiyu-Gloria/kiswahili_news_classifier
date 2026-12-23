"""
STEP 2b - BUILD THE 2026 TEST SET FROM THE GROUP'S LABELS
Project : Kiswahili News Topic Classification

Run AFTER every annotator has filled in their sheet in data/annotation/:
    python 02b_build_2026_set.py

What this script does:
  1. Loads the collected articles and every labels_<name>.csv sheet
  2. Checks the labels (allowed words only, nothing left blank)
  3. Measures agreement between annotators:
       - percent agreement
       - Cohen's kappa for every PAIR of annotators
       - Fleiss' kappa for ALL annotators together (when there are 3+)
  4. Decides each article's final label by MAJORITY VOTE
     - ties go to data/annotation/disagreements.csv for group discussion;
       the group's decisions are written in data/annotation/adjudicated.csv
  5. Removes articles labelled "none" and any that also appear in MasakhaNEWS
  6. Saves data/processed/test_2026.csv in the same format as test.csv

Why kappa and not just % agreement?
  Two people would agree sometimes even by guessing at random. Kappa
  subtracts that chance agreement: 1 = perfect, 0 = no better than chance.
  Common reading: 0.61-0.80 substantial, above 0.80 almost perfect.
"""

from collections import Counter
from itertools import combinations

import pandas as pd
from sklearn.metrics import cohen_kappa_score

import config
import utils

COLLECTION_CSV = config.RAW_DIR / "swa_2026_collection.csv"
SHEETS_DIR = config.DATA_DIR / "annotation"
ADJUDICATED_CSV = SHEETS_DIR / "adjudicated.csv"       # group decisions on ties
DISAGREEMENTS_CSV = SHEETS_DIR / "disagreements.csv"   # ties still to decide
ALLOWED = set(config.LABEL_NAMES) | {"none"}            # "none" = no topic fits


# ---------------------------------------------------------------
# 1. Load articles and annotation sheets
# ---------------------------------------------------------------
articles = pd.read_csv(COLLECTION_CSV)
sheet_files = sorted(SHEETS_DIR.glob("labels_*.csv"))
if len(sheet_files) < 2:
    raise SystemExit("Need at least 2 annotation sheets (labels_<name>.csv) "
                     "to measure agreement.")

# one column per annotator: labels["sam"], labels["gloria"], ...
labels = pd.DataFrame({"id": articles["id"]})
for path in sheet_files:
    name = path.stem.replace("labels_", "")
    # Sheets saved with Excel's plain "CSV" option use the old Windows
    # encoding (cp1252) instead of UTF-8, so try UTF-8 first, then cp1252.
    try:
        sheet = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        sheet = pd.read_csv(path, encoding="cp1252")
        print(f"Note: {path.name} is not UTF-8 (saved by Excel as plain CSV) - "
              "read as cp1252; labels are unaffected.")
    # normalise: "Sports " / "SPORTS" -> "sports"
    sheet["label"] = sheet["label"].astype(str).str.strip().str.lower()
    labels = labels.merge(sheet[["id", "label"]].rename(columns={"label": name}),
                          on="id", how="left")
annotators = [c for c in labels.columns if c != "id"]
print("Annotators:", annotators, "| articles:", len(labels))


# ---------------------------------------------------------------
# 2. Validate: every article labelled, only allowed words used
# ---------------------------------------------------------------
problems = []
for name in annotators:
    bad = labels[~labels[name].isin(ALLOWED)]
    for _, row in bad.iterrows():
        blank = pd.isna(row[name]) or row[name] in ("nan", "")  # empty cell
        shown = "(blank)" if blank else f"'{row[name]}'"
        problems.append(f"  {name}: article {row['id']} has label {shown}")
if problems:
    print("\nFix these labels first (allowed: "
          + ", ".join(sorted(ALLOWED)) + "):")
    print("\n".join(problems))
    raise SystemExit(1)


# ---------------------------------------------------------------
# 3. Agreement
# ---------------------------------------------------------------
def fleiss_kappa(table):
    """Fleiss' kappa. `table` has one row per article and one column per
    category; each cell = how many annotators chose that category."""
    n = table.sum(axis=1).iloc[0]                 # annotators per article
    p_cat = table.sum(axis=0) / table.values.sum()  # share of each category
    # agreement within each article: fraction of annotator pairs that agree
    p_item = ((table ** 2).sum(axis=1) - n) / (n * (n - 1))
    p_observed, p_chance = p_item.mean(), (p_cat ** 2).sum()
    return (p_observed - p_chance) / (1 - p_chance)


agreement_rows = []
for a, b in combinations(annotators, 2):
    agreement_rows.append({
        "measure": f"Cohen's kappa ({a} vs {b})",
        "value": round(cohen_kappa_score(labels[a], labels[b]), 3)})
all_agree = (labels[annotators].nunique(axis=1) == 1).mean()
agreement_rows.append({"measure": "All annotators agree (%)",
                       "value": round(100 * all_agree, 1)})
if len(annotators) >= 3:
    counts = labels[annotators].apply(lambda r: pd.Series(Counter(r)), axis=1)
    agreement_rows.append({"measure": "Fleiss' kappa (all annotators)",
                           "value": round(fleiss_kappa(counts.fillna(0)), 3)})

agreement = pd.DataFrame(agreement_rows)
agreement.to_csv(config.RESULTS_DIR / "annotation_agreement.csv", index=False)
print("\n=== Inter-annotator agreement ===")
print(agreement.to_string(index=False))


# ---------------------------------------------------------------
# 4. Final label = majority vote (+ group decisions for ties)
# ---------------------------------------------------------------
def majority(row):
    """Return the label most annotators chose, or None if there is a tie."""
    top = Counter(row[annotators]).most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return None
    return top[0][0]


labels["final"] = labels.apply(majority, axis=1)

# apply the group's decisions for tied articles, if any were recorded
if ADJUDICATED_CSV.exists():
    decided = pd.read_csv(ADJUDICATED_CSV)
    decided["label"] = decided["label"].str.strip().str.lower()
    labels = labels.merge(decided.rename(columns={"label": "adjudicated"}),
                          on="id", how="left")
    labels["final"] = labels["adjudicated"].fillna(labels["final"])
    labels = labels.drop(columns="adjudicated")

ties = labels[labels["final"].isna()]
if len(ties):
    out = ties.merge(articles[["id", "headline"]], on="id")
    out.to_csv(DISAGREEMENTS_CSV, index=False, encoding="utf-8-sig")
    print(f"\n{len(ties)} articles are tied - discuss them as a group, then "
          f"write the decisions in {ADJUDICATED_CSV.name} (columns: id,label) "
          f"and run this script again. List saved to {DISAGREEMENTS_CSV}")
    raise SystemExit(1)


# ---------------------------------------------------------------
# 5. Build the processed test set
# ---------------------------------------------------------------
data = articles.merge(labels[["id", "final"]], on="id")
removed_none = (data["final"] == "none").sum()
data = data[data["final"] != "none"].copy()

# same input format as the training data: "Headline. Body text"
def body_without_headline(headline, body):
    """News websites repeat the headline at the top of the article body, so
    the collected text often STARTS with the headline. MasakhaNEWS bodies
    don't (6 of 1,658), so we remove it here; otherwise build_input would put
    the headline in twice and the 2026 inputs would look different from
    the training data."""
    headline, body = str(headline).strip(), str(body).strip()
    if headline and body.startswith(headline):
        body = body[len(headline):].lstrip(" .:-\u2013")   # also drop separators
    return body


data["text"] = [utils.build_input(h, body_without_headline(h, t))
                for h, t in zip(data["headline"], data["text"])]

# make sure none of these articles also appear in MasakhaNEWS (would be leakage)
masakha = pd.concat([pd.read_csv(p)["text"] for p in
                     (config.TRAIN_CSV, config.VAL_CSV, config.TEST_CSV)])
overlap = data["text"].isin(set(masakha))
data = data[~overlap]

# BBC = same source as training data (time drift only);
# other outlets = new source (time drift + source shift)
data["source_group"] = data["outlet"].apply(
    lambda o: "same_source_bbc" if "bbc" in str(o).lower() else "new_source_local")

data["label_name"] = data["final"]
data["label"] = data["label_name"].map(config.LABEL2ID)
out_cols = ["id", "text", "label", "label_name", "outlet", "country",
            "source_group", "pub_date", "url"]
data[out_cols].to_csv(config.TEST_2026_CSV, index=False)

print(f"\nRemoved {removed_none} articles labelled 'none' and "
      f"{overlap.sum()} that overlap with MasakhaNEWS.")
print(f"Saved {len(data)} articles to {config.TEST_2026_CSV}\n")
print("Articles per topic and outlet:")
print(pd.crosstab(data["label_name"], data["outlet"], margins=True).to_string())
