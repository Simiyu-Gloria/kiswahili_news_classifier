"""
label_tool.py - LABEL THE 2026 ARTICLES IN THE TERMINAL
Project : Kiswahili News Topic Classification

A faster, safer alternative to labelling in Excel: it shows one article at
a time, you press a number for the topic, optionally type a note, and your
sheet is saved after EVERY article (so you can stop and continue later).

Usage:
    python label_tool.py sam            # labels data/annotation/labels_sam.csv
    python label_tool.py sam --redo A012   # change the label of one article

Keys:
    1-7  topic (shown on screen)      0  none (no topic fits)
    m    show more of the article     s  skip for now
    q    save and quit

Labels are written in exactly the format 02b_build_2026_set.py expects.
Read docs/annotation_guidelines.md before you start.
"""

import argparse
import sys
import textwrap

import pandas as pd

import config

# Windows terminals sometimes can't print Kiswahili quotes like ’ “ ” -
# this makes printing safe instead of crashing.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SHEETS_DIR = config.DATA_DIR / "annotation"
CHOICES = {str(i + 1): name for i, name in enumerate(config.LABEL_NAMES)}
CHOICES["0"] = "none"
PREVIEW_WORDS = 250   # words shown first; press m to see the rest


def show(row, number, total, all_words=False):
    """Print one article: progress, id, headline and (part of) the text."""
    words = str(row["text"]).split()
    shown = words if all_words else words[:PREVIEW_WORDS]
    print("\n" + "=" * 78)
    print(f"[{number}/{total}]  {row['id']}")
    print("HEADLINE: " + str(row["headline"]))
    print("-" * 78)
    print(textwrap.fill(" ".join(shown), width=78))
    if len(shown) < len(words):
        print(f"... ({len(words) - len(shown)} more words - press m to read on)")
    print("-" * 78)
    print("  ".join(f"{k}={v}" for k, v in CHOICES.items())
          + "   m=more  s=skip  q=quit")


def main():
    ap = argparse.ArgumentParser(description="Label 2026 articles one by one")
    ap.add_argument("annotator", help="your name as in labels_<name>.csv")
    ap.add_argument("--redo", metavar="ID", help="re-label one article by id")
    args = ap.parse_args()

    path = SHEETS_DIR / f"labels_{args.annotator}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found - create it with: "
                         f"python 02a_collect_2026.py --sheets {args.annotator}")
    # keep_default_na=False: empty cells stay "" instead of becoming NaN
    sheet = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)

    # which rows to work on: one article (--redo) or all unlabelled ones
    if args.redo:
        todo = sheet.index[sheet["id"] == args.redo].tolist()
        if not todo:
            raise SystemExit(f"No article with id {args.redo}")
    else:
        todo = sheet.index[sheet["label"].str.strip() == ""].tolist()
    done_before = len(sheet) - len(sheet.index[sheet["label"].str.strip() == ""])
    print(f"{done_before}/{len(sheet)} already labelled, {len(todo)} to go.")

    for count, i in enumerate(todo, start=1):
        row = sheet.loc[i]
        show(row, done_before + count, len(sheet))
        while True:
            key = input("Topic: ").strip().lower()
            if key == "m":                      # show the full article
                show(row, done_before + count, len(sheet), all_words=True)
            elif key in ("s", "q") or key in CHOICES:
                break
            else:
                print("Please type one of: " + ", ".join(CHOICES) + ", m, s, q")
        if key == "q":
            break
        if key == "s":
            continue
        note = input("Note (Enter to skip): ").strip()
        sheet.loc[i, "label"] = CHOICES[key]
        sheet.loc[i, "notes"] = note
        # save after every article so nothing is lost if you stop
        sheet.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"  saved: {row['id']} -> {CHOICES[key]}")

    left = (sheet["label"].str.strip() == "").sum()
    print(f"\nSaved {path}. {len(sheet) - left}/{len(sheet)} labelled, {left} left.")
    print("Labels so far:", sheet.loc[sheet["label"] != "", "label"]
          .value_counts().to_dict())


if __name__ == "__main__":
    main()
