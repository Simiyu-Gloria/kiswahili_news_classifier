# Handover - Kiswahili News Topic Classification

**MIT 8331 NLP Mini Project 2026 · Group: Sam, Gloria, Kate · Branch: `sam`**

This document is everything you need to finish the project without having been
part of the earlier work: what exists, why it was done that way, and exactly what
is left, split between **Kate (Phases 5-7)** and **Gloria (Phase 8)**.

---

## 1. Status at handover

| Phase | What | Status |
|---|---|---|
| 0 | Shared settings (`config.py`, `utils.py`), pinned versions | Done |
| 1 | Problem statement, research questions (`docs/problem_statement.md`) | Done |
| 2 | 2026 test set: collection, 3-annotator labelling, kappa, adjudication | Done |
| 3 | TF-IDF baselines tuned on validation, scored on both test sets | Done |
| 4 | Token-length analysis -> model and `max_length` choice | Done |
| 5 | Fine-tune AfroXLMR + XLM-R, 3 seeds each (Colab GPU) | **Kate** - code ready |
| 6 | Final evaluation, RQ1-RQ3, error analysis | **Kate** - code ready |
| 7 | Gradio demo, deployed on Hugging Face Spaces | **Kate** - code ready |
| 8 | Concept paper, PPT, final README, merge to `main` | **Gloria** |

All code for Phases 5-7 is written and tested (on a small stand-in model - the
real runs happen on Colab). Nothing needs to be programmed from scratch.

---

## 2. The project in one page

**Problem.** Kiswahili news is published online in large volumes, and sorting it
by topic by hand does not scale. Models built for African languages (AfroXLMR)
score well on the MasakhaNEWS benchmark, but that benchmark is (a) frozen in time
(articles from before 2023) and (b) single-source (all 2,371 Swahili articles are
from BBC Swahili - checked from the URLs). Nobody knows how well such a model
works on news published today by local outlets.

**Research questions.**
- **RQ1 - time drift:** MasakhaNEWS test vs **2026 BBC** (same source, newer).
- **RQ2 - source shift:** **2026 BBC** vs **2026 Taifa Leo** (same year, new local source).
- **RQ3 - pre-training:** **AfroXLMR-base** vs **XLM-R-base** (identical size and
  tokens; only AfroXLMR's extra African-language pre-training differs).

**Data.**
- Training: MasakhaNEWS Swahili - 1,658 train / 237 validation / 476 test, 7 topics.
- Our 2026 test set: 73 articles collected, 3 labelled `none` and removed ->
  **70 articles** (BBC 34, Taifa Leo 36). Labelled independently by Sam, Gloria
  and Kate. **Fleiss' kappa 0.728** (substantial). Cohen's kappa: Kate-Sam 0.823,
  Gloria-Kate 0.687, Gloria-Sam 0.680. 6 three-way ties decided by group
  discussion (`data/annotation/adjudicated.csv`).

**Results so far (macro-F1).**

| Model | MasakhaNEWS test | 2026 all | 2026 BBC | 2026 Taifa Leo |
|---|---|---|---|---|
| TF-IDF + Naive Bayes | 0.755 | 0.549 | 0.532 | 0.656 |
| TF-IDF + Logistic Regression | 0.791 | 0.700 | 0.713 | 0.713 |

First finding: a clear drop on 2026 news (0.79 -> 0.70). Technology is hit
hardest (only 3 of 14 recognised) - likely new vocabulary (AI, cyber attacks)
that barely appears in the older training data.

**Token analysis (Phase 4).** Kiswahili averages **1.61 tokens per word**; **75%**
of training articles exceed 512 tokens (86% exceed 256), so we use the maximum,
`max_length = 512`, keeping the headline and opening paragraphs. AfroXLMR and
XLM-R produce **identical tokens**, so RQ3 is a clean comparison of pre-training.

---

## 3. Decisions made, and why (you'll need these for the paper)

| Decision | Why |
|---|---|
| Build our own 2026 test set | MasakhaNEWS alone = re-running a published benchmark (weak originality, weak "data collection"). Our set is new, human-labelled data answering new questions. |
| BBC 2026 included as a **control** | Same source as training, only newer -> isolates time drift (RQ1). Taifa Leo vs BBC 2026 then isolates source shift (RQ2). |
| Mwananchi (Tanzania) dropped | Its `robots.txt` forbids automated collection; our collector respects robots.txt. |
| 3 independent annotators + kappa | Human ground truth needs a measured reliability; majority vote for final labels, group decision on 3-way ties. |
| Macro-F1 as main metric | Topics are imbalanced (entertainment 68 vs sports 350 training articles); macro-F1 weights each topic equally. Averaged over the topics **present** in each test set (e.g. BBC 2026 has no business articles). |
| Settings chosen on **validation**, never test | Grid search (baselines) and early stopping (transformers) use validation only, so test scores stay honest. |
| AfroXLMR-**base** and XLM-R-**base** | Same architecture and tokens -> fair RQ3; base size fits a free Colab T4. |
| 3 seeds per model, report mean +/- std | Small data -> results vary run to run; a difference smaller than the std is noise. |
| Headline + body as input, light cleaning only | Headline is the most topic-revealing part and survives truncation; transformers were pre-trained on normal text, so no lowercasing/stopword removal. |
| Repeated headline removed from 2026 texts | Websites repeat the headline at the top of the body; MasakhaNEWS bodies don't. Removing it keeps the 2026 inputs in the training format. |
| Plain base models, not already fine-tuned checkpoints | The brief requires us to fine-tune; checkpoints already trained on MasakhaNEWS would skip requirement 4. |

---

## 4. Kate - Phases 5, 6 and 7

**One-time setup (10 min).**
1. A **Hugging Face account** (huggingface.co) and an **access token with write
   permission**: Settings -> Access Tokens -> New token -> type *Write*. Keep it private.
2. A Google account for **Colab** (colab.research.google.com).
3. On your laptop: `git checkout sam && git pull`, then set up the environment as in
   the README (`venv`, `python -m pip install -r requirements.txt`).

### Phase 5 - Fine-tuning (2-3 hours, mostly waiting)
1. In Colab: **File -> Open notebook -> GitHub** tab -> paste
   `https://github.com/Simiyu-Gloria/kiswahili_news_classifier`, choose branch
   **sam**, open `notebooks/04_finetune_colab.ipynb`.
2. **Runtime -> Change runtime type -> T4 GPU -> Save.**
3. Run the cells in order. Each cell has instructions. Cell 4 is a 1-2 minute
   smoke test - only continue once it finishes without errors.
4. Cells 5 and 6 are the real runs (~30-60 min each). Keep the tab open.
   After each one, it's worth running cell 7 to download the results so far.
   If Colab disconnects, follow the note in cell 5 (re-run only the missing seeds).
5. Cell 7 downloads `runs.zip`. Cell 8 uploads the best model to Hugging Face
   (replace `YOUR-HF-USERNAME`).
6. On your laptop, unzip `runs.zip` **into the project folder** so you get
   `results/runs/run_metrics.csv` etc. Then in `config.py` set
   `HF_MODEL_ID = "your-username/kiswahili-news-classifier"` and commit:
   ```bash
   git add results/runs config.py
   git commit -m "P5: fine-tuning results (AfroXLMR, XLM-R x 3 seeds)"
   git push
   ```
**Done when:** `results/runs/` has 12 prediction files + `run_metrics.csv` +
`best_run.json`, and the model page exists on huggingface.co.

### Phase 6 - Evaluation (1-2 hours)
1. `python 05_evaluate.py` (seconds). It prints the results table, the RQ1-RQ3
   differences, F1 per topic and the error analysis, and saves everything in `results/`.
2. Read `results/error_analysis_2026.csv` (every 2026 mistake, with each
   annotator's label) and `results/error_analysis_masakhanews.csv`. Pick **5-10
   telling examples** - e.g. technology articles predicted as something else, or
   mistakes on articles where we annotators also disagreed.
3. Write **the results and error-analysis sections** for Gloria (1-2 pages):
   the table from `final_results.csv`, the chart `comparison_macro_f1.png`, one
   paragraph per RQ, and the examples. Use the std: a difference smaller than
   it is within noise.
4. Commit: `git add results && git commit -m "P6: final evaluation" && git push`.

**Done when:** RQ1-RQ3 each have a number, a sentence of interpretation, and the
write-up is with Gloria.

### Phase 7 - Demo (about 1 hour)
1. Locally: `python app.py` -> open http://127.0.0.1:7860, try the examples and a
   real 2026 article. Take 2-3 screenshots for the PPT.
2. Deploy free on Hugging Face Spaces:
   - huggingface.co -> **New Space** -> name `kiswahili-news-demo`, SDK **Gradio**,
     hardware **CPU basic (free)**, public.
   - Upload `app.py`, plus a `requirements.txt` containing:
     ```
     transformers==5.27.1
     torch
     ```
   - Space **Settings -> Variables** -> add `HF_MODEL_ID` = your model id.
   - Wait for the build (~5 min); the Space shows the app.
3. Put the Space link in the README (and give it to Gloria for the paper/PPT).

**Done when:** the public Space link works on someone else's phone.

---

## 5. Gloria - Phase 8: concept paper, PPT, repo

You can **start now**: everything except the fine-tuned results already exists.
Add Kate's results section when it arrives.

### Concept paper (max 10 pages) - brief item -> where the content is
| Brief item | Content source |
|---|---|
| (i) problem & justification | `docs/problem_statement.md` sections 1-2, 6 |
| (ii) domain & language | `docs/problem_statement.md` sections 1, 7 |
| (iii) dataset, source, collection | MasakhaNEWS (section 2 above); 2026 set: `02a_collect_2026.py`, `docs/annotation_guidelines.md`, kappa from `results/annotation_agreement.csv` |
| (iv) preparation & preprocessing | `01_data_preparation.py`, `02b_build_2026_set.py` (cleaning, headline+body, duplicate checks, headline fix) |
| (v) base model & justification | Section 3 above; `results/token_length_stats.csv`, `token_length_distribution.png` |
| (vi) fine-tuning approach | `04_finetune.py` header + `config.py` section 7 (learning rate 2e-5, batch 16 effective, up to 5 epochs, early stopping, 3 seeds) |
| (vii) evaluation methodology & metrics | Macro-F1 (why: section 3), 4 test sets, baselines (`02_baseline_tfidf.py`), mean +/- std |
| Results & discussion | Kate's write-up (Phase 6) |
| Limitations | Section 6 below |
| GitHub link | `https://github.com/Simiyu-Gloria/kiswahili_news_classifier` (after merge, see below) |

### PPT (10-12 slides suggested)
Title -> problem -> RQs -> data (MasakhaNEWS + our 2026 set, kappa) -> method
pipeline -> model choice (token chart) -> results table/chart -> RQ answers ->
error examples -> demo (screenshots + Space link) -> limitations & future work -> repo link.

### Repo (at the end)
1. Update the "Results so far" table in `README.md` with the fine-tuned rows
   (from `results/final_results.csv`) and add the demo link.
2. On GitHub, open a **pull request from `sam` into `main`** and merge it, so the
   link in the paper and PPT shows the finished project on the default branch.

**Done when:** paper (<= 10 pages) and PPT both include the working GitHub link,
and `main` contains everything.

---

## 6. Limitations to state in the paper
- The 2026 set is small (70) and uneven: **religion 2, business 4** articles (BBC
  2026 has no business), so per-topic scores there are unreliable; results on it are
  indicative.
- One annotator used `entertainment` more broadly for feature / human-interest
  stories (22 vs 8-11); majority vote resolved most cases. This explains the lower
  Gloria-vs-others kappa and is a known difficulty of feature articles.
- Only one local outlet (Tanzanian outlet excluded by robots.txt), so RQ2 is Kenya-only.
- About 75% of articles exceed 512 tokens and are truncated.
- Single-label topics; real articles can span topics.
- Scores can differ slightly with other library versions (pinned in `requirements.txt`).

---

## 7. Troubleshooting
- **`ModuleNotFoundError` though installed:** your terminal uses another Python.
  `which python` must point into `venv/`. Anaconda users:
  `conda config --set auto_activate_base false`, reopen the terminal, re-activate.
- **Saving CSVs in Excel:** use *CSV UTF-8*, not plain *CSV* (plain CSV breaks ’ “ ”).
- **Colab "CUDA out of memory":** in `config.py` set `BATCH_SIZE = 4` and
  `GRAD_ACCUM = 4` (same effective batch), commit, re-clone in Colab.
- **Colab disconnected:** see notebook cell 5 - re-run only the missing seeds.
- **Git:** always `git pull` before you start; commit small, push often; work on `sam`.

---

## 8. Who did what (for the contribution statement)
- **Gloria:** initial repository, MasakhaNEWS preparation and first TF-IDF
  baselines; annotation of the 2026 set; Phase 8.
- **Sam:** project restructuring (shared config, pinned versions), problem
  statement, 2026 collection pipeline and annotation guidelines, labelling tool,
  annotation coordination and adjudication, tuned baselines on both test sets,
  token analysis, preparation of the Phase 5-7 code and this handover; annotation.
- **Kate:** annotation of the 2026 set; Phases 5-7.
