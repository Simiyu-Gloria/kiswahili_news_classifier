"""
app.py - DEMO: CLASSIFY A KISWAHILI NEWS ARTICLE (Phase 7)
Project : Kiswahili News Topic Classification

A small web app (Gradio): paste a Kiswahili headline and article, and the
fine-tuned model shows the predicted topic with a confidence for each of the
7 topics. This is the "Demonstration" requirement of the project brief.

Which model does it use?  (first one found)
  1. the environment variable HF_MODEL_ID   (used on Hugging Face Spaces)
  2. HF_MODEL_ID in config.py               (after the model is uploaded)
  3. the local folder models/best           (right after fine-tuning)

Run on your laptop:   python app.py      -> open the http://127.0.0.1:7860 link
Deploy for free:      see "Phase 7" in docs/HANDOVER.md (Hugging Face Spaces)

This file does not import utils.py, so it can be uploaded to a Space on its
own; clean_text below is an exact copy of utils.clean_text - keep them identical.
"""

import os
import re
from pathlib import Path

import gradio as gr
from transformers import pipeline

LOCAL_MODEL = Path(__file__).resolve().parent / "models" / "best"
PLACEHOLDER = "YOUR-HF-USERNAME/kiswahili-news-classifier"


def pick_model():
    """Decide where to load the model from (see the list at the top)."""
    model_id = os.environ.get("HF_MODEL_ID")
    if not model_id:
        try:
            import config                      # present when run inside the repo
            model_id = config.HF_MODEL_ID
        except ImportError:
            model_id = None
    if model_id and model_id != PLACEHOLDER:
        return model_id
    if LOCAL_MODEL.exists():
        return str(LOCAL_MODEL)
    raise SystemExit("No model found: set HF_MODEL_ID in config.py (after uploading "
                     "the model in Phase 5) or fine-tune first so models/best exists.")


def clean_text(text):
    """Same light cleaning as the training data (copy of utils.clean_text)."""
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove web links
    text = re.sub(r"\s+", " ", text)               # collapse spaces / new lines
    return text.strip()


MODEL = pick_model()
# top_k=None -> scores for ALL 7 topics, not just the best one
# truncation -> long articles are cut to 512 tokens, exactly as in training
classifier = pipeline("text-classification", model=MODEL, top_k=None,
                      truncation=True, max_length=512)


def classify(headline, article):
    """Build the input exactly like the training data ('Headline. Body') and
    return {topic: confidence} for the gr.Label display."""
    headline, article = clean_text(headline), clean_text(article)
    if not article and not headline:
        return {}
    text = f"{headline}. {article}" if headline else article
    scores = classifier(text)
    scores = scores[0] if isinstance(scores[0], list) else scores   # version-safe
    return {s["label"]: float(s["score"]) for s in scores}


# Short example texts written for this demo (not taken from any news site)
EXAMPLES = [
    ["Harambee Stars yaibwaga Uganda mabao mawili kwa moja",
     "Timu ya taifa ya soka, Harambee Stars, ilipata ushindi muhimu jana katika "
     "uwanja wa Kasarani baada ya kuifunga Uganda mabao 2-1. Kocha wa timu alisema "
     "wachezaji walionyesha nidhamu na sasa wanajiandaa kwa mechi ijayo ya kufuzu."],
    ["Benki Kuu yapunguza kiwango cha riba",
     "Benki Kuu imetangaza kupunguza kiwango cha riba ili kuchochea ukuaji wa "
     "uchumi. Wafanyabiashara wanatarajia mikopo kuwa nafuu na bei za bidhaa "
     "sokoni kutulia katika miezi ijayo."],
    ["Programu mpya ya simu yasaidia wakulima kutabiri hali ya hewa",
     "Wataalamu wa teknolojia wamezindua programu ya simu inayotumia akili mnemba "
     "kuwapa wakulima taarifa za hali ya hewa. Programu hiyo inafanya kazi hata "
     "kwenye simu za kawaida kupitia ujumbe mfupi."],
]

demo = gr.Interface(
    fn=classify,
    inputs=[gr.Textbox(label="Kichwa cha habari (headline) - optional", lines=1),
            gr.Textbox(label="Habari (article text)", lines=10,
                       placeholder="Bandika habari ya Kiswahili hapa...")],
    outputs=gr.Label(num_top_classes=7, label="Predicted topic"),
    title="Kiswahili News Topic Classifier",
    description=(
        "Paste a Kiswahili news article to see its predicted topic: business, "
        "entertainment, health, politics, religion, sports or technology. "
        "Model: AfroXLMR / XLM-R fine-tuned on MasakhaNEWS (BBC Swahili) - "
        "MIT 8331 NLP Mini Project 2026, Strathmore University. "
        f"Loaded from: {MODEL}"),
    examples=EXAMPLES,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
