"""
STEP 5 - FINE-TUNE THE PRE-TRAINED MODELS (run on a GPU, e.g. Google Colab)
Project : Kiswahili News Topic Classification

What fine-tuning means here:
  AfroXLMR and XLM-R were pre-trained on huge amounts of unlabelled text, so
  they already "understand" Kiswahili - but they know nothing about news
  topics. We add a small classification layer (7 outputs, one per topic) on
  top and continue training the WHOLE model on the labelled MasakhaNEWS
  training articles. That turns a general language model into a news-topic
  classifier.

Experimental design:
  2 models (AfroXLMR-base, XLM-R-base: same size, same tokens - only the
  pre-training differs) x 3 random seeds = 6 runs. Results on a small dataset
  vary between runs, so we report the mean +/- standard deviation over seeds.
  Every run uses exactly the same settings (config.py section 7).

  The validation set picks the best epoch (early stopping). The test sets
  are only used at the very end, for scoring.

Usage (normally from notebooks/04_finetune_colab.ipynb):
    python 04_finetune.py --model afroxlmr            # 3 seeds of one model
    python 04_finetune.py --model all                 # all 6 runs
    python 04_finetune.py --model afroxlmr --seeds 42 --limit 64 --epochs 1
                                                      # quick smoke test
    python 04_finetune.py --push YOUR-HF-USERNAME/kiswahili-news-classifier
                                                      # upload the best model

Outputs (all small enough for GitHub):
    results/runs/<model>_seed<seed>_<test_set>.csv   every prediction
    results/runs/run_metrics.csv                     one row per run x test set
    results/runs/training_log.csv                    validation score per epoch
    results/runs/best_run.json                       which run was best
    models/best/                                     best model (NOT in git)
"""

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback,
                          Trainer, TrainingArguments)

import config
import utils


# ---------------------------------------------------------------
# Data
# ---------------------------------------------------------------
def load_splits(limit=None):
    """Train / validation / every test set, as pandas dataframes.
    `limit` keeps only the first N rows of each - for quick smoke tests."""
    splits = {"train": pd.read_csv(config.TRAIN_CSV),
              "validation": pd.read_csv(config.VAL_CSV),
              "masakhanews_test": pd.read_csv(config.TEST_CSV)}
    if config.TEST_2026_CSV.exists():
        splits["2026_all"] = pd.read_csv(config.TEST_2026_CSV)
    if limit:
        splits = {k: v.head(limit) for k, v in splits.items()}
    return splits


def tokenize(df, tokenizer):
    """Turn text into token ids. truncation=True cuts every article to
    config.MAX_LENGTH tokens (Phase 4: headline + opening paragraphs kept).
    No padding here - the data collator pads each batch to its longest
    article, which is faster than padding everything to 512."""
    ds = Dataset.from_pandas(df[["text", "label"]].reset_index(drop=True))
    ds = ds.map(lambda batch: tokenizer(batch["text"], truncation=True,
                                        max_length=config.MAX_LENGTH),
                batched=True, remove_columns=["text"])
    return ds.rename_column("label", "labels")   # the name Trainer expects


def macro_f1_metric(eval_pred):
    """Called by Trainer after every epoch on the validation set. Same
    scoring function as the baselines, so the numbers are comparable."""
    logits, labels = eval_pred
    return utils.compute_metrics(labels, np.argmax(logits, axis=-1))


# ---------------------------------------------------------------
# One training run = one model + one seed
# ---------------------------------------------------------------
def run_once(model_key, hub_name, seed, splits, epochs, tmp_dir):
    utils.set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(hub_name)
    # loads the pre-trained model and adds a NEW, randomly initialised
    # 7-way classification layer on top (that layer is what we train from 0)
    model = AutoModelForSequenceClassification.from_pretrained(
        hub_name, num_labels=len(config.LABEL_NAMES),
        id2label=config.ID2LABEL, label2id=config.LABEL2ID)

    data = {name: tokenize(df, tokenizer) for name, df in splits.items()}

    args = TrainingArguments(
        output_dir=str(tmp_dir),
        num_train_epochs=epochs,
        learning_rate=config.LEARNING_RATE,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE * 2,
        gradient_accumulation_steps=config.GRAD_ACCUM,
        # transformers 5.x: a float below 1 here means a RATIO of all steps
        warmup_steps=config.WARMUP_RATIO,
        weight_decay=config.WEIGHT_DECAY,
        eval_strategy="epoch",          # score on validation after every epoch
        save_strategy="epoch",          # keep a checkpoint every epoch...
        save_total_limit=1,             # ...but only the best one on disk
        load_best_model_at_end=True,    # end with the best epoch, not the last
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),  # half precision on GPU: ~2x faster
        seed=seed,
        logging_steps=50,
        report_to="none",               # no external experiment trackers
    )
    trainer = Trainer(
        model=model, args=args,
        train_dataset=data["train"], eval_dataset=data["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=macro_f1_metric,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config.PATIENCE)],
    )

    start = time.time()
    trainer.train()
    minutes = round((time.time() - start) / 60, 1)

    # validation score after each epoch (read BEFORE the extra evaluate()
    # below, which would otherwise add a duplicate last entry)
    log = [{"model": model_key, "seed": seed, "epoch": round(e["epoch"], 2),
            "val_macro_f1": e["eval_macro_f1"]}
           for e in trainer.state.log_history if "eval_macro_f1" in e]
    # validation score of the epoch that was kept (the best one)
    val = trainer.evaluate(data["validation"])

    # predict every test set and save each prediction with its probability
    metrics_rows = []
    for name in [n for n in splits if n not in ("train", "validation")]:
        out = trainer.predict(data[name])
        probs = torch.softmax(torch.tensor(out.predictions), dim=-1).numpy()
        pred = probs.argmax(axis=-1)
        df = splits[name].drop(columns=["text"]).reset_index(drop=True).copy()
        df["pred"] = pred
        df["pred_name"] = [config.LABEL_NAMES[i] for i in pred]
        df["confidence"] = probs.max(axis=-1).round(4)
        df.to_csv(config.RUNS_DIR / f"{model_key}_seed{seed}_{name}.csv", index=False)
        metrics_rows.append({"model": model_key, "seed": seed, "test_set": name,
                             "val_macro_f1": round(val["eval_macro_f1"], 4),
                             "train_minutes": minutes,
                             **utils.compute_metrics(df["label"], pred)})
    return trainer, tokenizer, metrics_rows, log, val["eval_macro_f1"]


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def append_csv(rows, path):
    """Add rows to a CSV (create it the first time). Re-running a model/seed
    replaces its old rows instead of duplicating them."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        keys = set(zip(new["model"], new["seed"]))
        old = old[[k not in keys for k in zip(old["model"], old["seed"])]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def train(model_keys, seeds, epochs, limit, model_path_override=None):
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits(limit)
    best_file = config.RUNS_DIR / "best_run.json"
    best = json.loads(best_file.read_text()) if best_file.exists() else {"val_macro_f1": -1}
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available()
          else "none - this will be VERY slow, use Colab with a GPU runtime")

    for key in model_keys:
        hub_name = model_path_override or config.MODELS[key]
        for seed in seeds:
            print(f"\n=== {key} ({hub_name}) | seed {seed} ===")
            tmp = config.PROJECT_ROOT / "models" / "tmp"
            trainer, tokenizer, rows, log, val_f1 = run_once(
                key, hub_name, seed, splits, epochs, tmp)
            append_csv(rows, config.RUNS_DIR / "run_metrics.csv")
            append_csv(log, config.RUNS_DIR / "training_log.csv")
            print(pd.DataFrame(rows)[["test_set", "accuracy", "macro_f1"]].to_string(index=False))

            # keep only the best model so far (chosen on VALIDATION, never test)
            if val_f1 > best["val_macro_f1"]:
                if config.BEST_MODEL_DIR.exists():
                    shutil.rmtree(config.BEST_MODEL_DIR)
                trainer.save_model(str(config.BEST_MODEL_DIR))
                tokenizer.save_pretrained(str(config.BEST_MODEL_DIR))
                best = {"model": key, "hub_name": hub_name, "seed": seed,
                        "val_macro_f1": round(val_f1, 4)}
                best_file.write_text(json.dumps(best, indent=2))
                print(f"New best model: {key} seed {seed} (val macro-F1 {val_f1:.4f})")
            shutil.rmtree(tmp, ignore_errors=True)   # free disk space
            del trainer
            torch.cuda.empty_cache()

    print("\nAll runs finished. Best:", best)


def push(repo_id):
    """Upload models/best to the Hugging Face Hub so the demo app can load it.
    Needs `huggingface-cli login` (or the notebook's login cell) first."""
    model = AutoModelForSequenceClassification.from_pretrained(str(config.BEST_MODEL_DIR))
    tokenizer = AutoTokenizer.from_pretrained(str(config.BEST_MODEL_DIR))
    model.push_to_hub(repo_id)
    tokenizer.push_to_hub(repo_id)
    print(f"Uploaded: https://huggingface.co/{repo_id}")
    print(f"Now set HF_MODEL_ID = \"{repo_id}\" in config.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fine-tune AfroXLMR / XLM-R")
    ap.add_argument("--model", choices=list(config.MODELS) + ["all"],
                    help="which model to fine-tune")
    ap.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--limit", type=int, help="use only N rows per split (testing)")
    ap.add_argument("--model-path", help="override the model location (testing)")
    ap.add_argument("--push", metavar="HF_REPO_ID", help="upload models/best to the Hub")
    args = ap.parse_args()

    if args.push:
        push(args.push)
    elif args.model:
        keys = list(config.MODELS) if args.model == "all" else [args.model]
        train(keys, args.seeds, args.epochs, args.limit, args.model_path)
    else:
        ap.print_help()
