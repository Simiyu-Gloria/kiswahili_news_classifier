# Phase 1 - Problem Identification (DRAFT for group review)

> Status: draft. Feeds Concept Paper sections (i) problem & justification and
> (ii) application domain & language. Edit freely; items marked **[TODO]** need
> a group decision or a citation before submission.

## 1. Background

Kiswahili is one of Africa's most widely spoken languages: it is an official
language of Kenya, Tanzania and Uganda and a working language of the African
Union and the East African Community **[TODO: cite a source for speaker numbers]**.
A large and growing volume of Kiswahili news is published online every day by
outlets such as Taifa Leo, Mwananchi, Habari Leo, BBC Swahili and DW Kiswahili.

Organising this content by topic (business, health, politics, sports, ...) is
needed by news aggregators, media-monitoring firms, researchers and newsrooms
themselves. Doing it by hand does not scale, and most ready-made text
classification tools are built for English and other high-resource languages.

## 2. Problem statement

There is no well-tested, openly available tool that automatically assigns topics
to Kiswahili news articles **as they are published today** by East African
outlets. Pre-trained language models adapted to African languages (e.g.
AfroXLMR) perform well on research benchmarks, but those benchmarks have two
limitations:

1. **They are frozen in time.** The MasakhaNEWS Swahili benchmark (Adelani et
   al., 2023) contains articles published before 2023. News vocabulary changes
   constantly (new people, events, technologies), so a model's benchmark score
   may overstate how well it works on news published in 2026.
2. **They come from a single source.** All 2,371 MasakhaNEWS Swahili articles
   come from BBC Swahili (verified from the dataset's URLs). Kenyan and
   Tanzanian outlets differ in vocabulary, spelling conventions and style, so it
   is unknown whether a model trained on BBC Swahili transfers to them.

As a result, an organisation wanting to deploy such a model in Kenya cannot tell
from published results how well it would actually perform.

## 3. Aim

To fine-tune a pre-trained African-language model to classify Kiswahili news
articles into seven topics, and to evaluate honestly how well it performs on
recent (2026) articles from local East African outlets.

## 4. Objectives

1. Prepare the MasakhaNEWS Swahili dataset for training and build classical
   TF-IDF baselines (Naive Bayes, Logistic Regression) as reference points.
2. Collect and manually label a new test set of 2026 Kiswahili news articles from
   BBC Swahili and the Kenyan outlet Taifa Leo, measuring inter-annotator agreement.
3. Fine-tune AfroXLMR-base and, for comparison, XLM-RoBERTa-base on the training
   data.
4. Evaluate all models on both the MasakhaNEWS test set and the 2026 test set
   using macro-F1, accuracy and per-class metrics, with an error analysis.
5. Deploy the best model in a web demo that classifies any pasted Kiswahili
   article.

## 5. Research questions

- **RQ1 (temporal drift):** How much does topic-classification performance drop
  when a model trained on pre-2023 Kiswahili news is applied to articles
  published in 2026?
- **RQ2 (source shift):** Does a model trained only on BBC Swahili articles
  perform as well on articles from a local Kenyan outlet (Taifa Leo)? BBC
  Swahili 2026 articles act as the control: same source, newer date.
- **RQ3 (value of African-language pre-training):** Does AfroXLMR, which received
  extra pre-training on African languages, outperform XLM-RoBERTa of the same
  size and architecture, and by how much do both outperform TF-IDF baselines?

## 6. Justification / practical value

- **Who benefits:** news aggregators and apps (automatic sections and feeds),
  media-monitoring and PR firms (tracking coverage of a client or sector),
  newsrooms and archives (tagging back-catalogues), and researchers studying
  Kiswahili media.
- **Why it matters for African-language NLP:** it shows how a model built for
  African languages can be adapted to a concrete task, and our 2026 test set
  checks whether benchmark results hold up in real use - something rarely
  reported for African languages.
- **Reusable outputs:** a fine-tuned model published on Hugging Face, an openly
  documented 2026 evaluation set (subject to copyright limits, see Scope), and a
  working demo.

## 7. Scope and limitations

- **Language:** standard Kiswahili news text only (no Sheng or code-switched
  social media text).
- **Topics:** the seven MasakhaNEWS categories - business, entertainment, health,
  politics, religion, sports, technology. Articles that fit none (e.g. weather,
  crime-only stories) are excluded from the 2026 set; each article gets one
  label.
- **2026 set:** 70 articles (BBC Swahili 34, Taifa Leo 36) labelled
  independently by three annotators (Fleiss' kappa 0.728). Topics are uneven
  (religion 2, business 4), so results on it are indicative, not definitive.
  A Tanzanian outlet (Mwananchi) was planned but excluded because its
  robots.txt forbids automated collection.
- **Copyright:** the articles belong to their publishers. We will store URLs,
  dates and our labels publicly; full article text is kept for academic use
  only **[TODO: confirm with the lecturer how to share this in the repo]**.
- **Compute:** base-size models only (about 270M parameters), trained on a free
  Colab GPU.

## 8. Key reference

Adelani, D. I., Masiak, M., Azime, I. A., et al. (2023). *MasakhaNEWS: News Topic
Classification for African Languages.* Proceedings of IJCNLP-AACL 2023.
https://github.com/masakhane-io/masakhane-news

**[TODO: add the AfroXLMR reference (Alabi et al., 2022, "Adapting Pre-trained
Language Models to African Languages via Multilingual Adaptive Fine-Tuning",
COLING 2022) and the XLM-R reference (Conneau et al., 2020, ACL).]**
