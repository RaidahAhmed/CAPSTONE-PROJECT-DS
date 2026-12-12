"""
Fake Job Advertisement Detector - Streamlit web application.

Authors: Ntale Raidah and Nawe Abaasa.

How it works
1. The user pastes a job advertisement.
2. The text is validated and cleaned in exactly the same way as in the training notebook.
3. A fine-tuned DistilBERT model (downloaded from the Hugging Face Hub, NOT stored in GitHub)
   produces a fraud risk score between 0 and 1.
4. Two thresholds (also downloaded from the Hub, chosen on validation data) turn the score into one of
   three outcomes: Legitimate-looking, Suspicious or Likely Fraudulent.
5. A transparent red-flag checklist explains the result. A high-severity red flag (fee request or
   request for sensitive personal details) raises "Legitimate-looking" to "Suspicious".

The application does not store or log the text that users paste.
"""
import html
import json
import re

import streamlit as st

# Hugging Face repository
HF_MODEL_ID = "RaidahAhmed/fake-job-detector-distilbert"

TIERS = ["Legitimate-looking", "Suspicious", "Likely Fraudulent"]
DEFAULT_THRESHOLDS = {"t_low": 0.07, "t_high": 0.59, "max_length": 256}   # used only if thresholds.json cannot be read

MIN_WORDS = 30          # shorter text is too little for a reliable result
MAX_CHARS = 20000       # protects the server from huge inputs

# ----------------------------------------------------------------------------------------------
# Text cleaning and red flags (copied from the training notebook so both see the same format)
# ----------------------------------------------------------------------------------------------
def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"#URL_[0-9a-fA-F]+#", " URL ", text)
    text = re.sub(r"#EMAIL_[0-9a-fA-F]+#", " EMAIL ", text)
    text = re.sub(r"#PHONE_[0-9a-fA-F]+#", " PHONE ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", " EMAIL ", text)
    text = re.sub(r"\+?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,6}(?!\d)", " PHONE ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


RED_FLAGS = {
    "Asks for a fee or payment": (
        "high",
        r"(registration|application|processing|training|medical|admin(istration)?|interview|uniform|security|visa|clearance)\s+(fee|fees|payment|deposit|charge)"
        r"|pay\s+(a|an|the)?\s*(small\s+)?(fee|deposit|amount)|send\s+(money|payment)|mobile\s*money|western\s+union|moneygram|bitcoin|gift\s*cards?"
        r"|refundable\s+(fee|deposit)"),
    "Asks for sensitive personal or financial details": (
        "high",
        r"bank\s+(account|details|login)|credit\s+card|social\s+security|ssn\b|passport\s+(copy|number|scan)|national\s+id|\bnin\b|pin\s+number|password"),
    "Contact through a chat app": (
        "medium", r"whats\s?app|telegram|signal\s+app|text\s+us\s+on"),
    "Contact through a free e-mail address": (
        "medium", r"@(gmail|yahoo|hotmail|outlook|aol|ymail)\.|free\s+email"),
    "Unrealistic promises": (
        "medium", r"guaranteed\s+(job|income|salary|payment)|no\s+experience\s+(needed|required|necessary)|earn\s+\$?\d[\d,]*\s*(per|a|/)\s*(day|week)|immediate\s+start|start\s+immediately|urgent(ly)?\s+(hiring|needed|required)"),
}

FLAG_EXPLANATIONS = {
    "Asks for a fee or payment": "Real employers do not ask you to pay to get a job or to be interviewed.",
    "Asks for sensitive personal or financial details": "Never send ID numbers, passport copies or bank details before you have verified the employer.",
    "Contact through a chat app": "Scammers prefer chat apps because they are hard to trace. Real companies also use official e-mail.",
    "Contact through a free e-mail address": "Established companies normally use an e-mail address with their own company domain.",
    "Unrealistic promises": "Guaranteed income, 'no experience needed' or extreme urgency are common scam hooks.",
}


def find_red_flags(text):
    t = str(text).lower()
    return [(name, sev) for name, (sev, pattern) in RED_FLAGS.items() if re.search(pattern, t)]


# ----------------------------------------------------------------------------------------------
# Input validation
# ----------------------------------------------------------------------------------------------
COMMON_ENGLISH = {"the", "and", "to", "of", "a", "in", "for", "with", "you", "we", "is", "are", "will", "our", "be", "as", "on", "or"}


def validate_input(text):
    """Return (ok, message, warning). 'message' explains a problem to a non-technical user."""
    text = (text or "").strip()
    if not text:
        return False, "Please paste a job advertisement first. The box is empty.", None
    words = text.split()
    if len(words) < MIN_WORDS:
        return False, (f"This text is too short ({len(words)} words). Please paste the whole advertisement "
                       f"(at least {MIN_WORDS} words) including the description and requirements."), None
    letters = sum(ch.isalpha() for ch in text)
    if letters / max(len(text), 1) < 0.5:
        return False, "This does not look like a job advertisement (it contains mostly numbers or symbols). Please paste normal text.", None
    share_english = sum(w.lower().strip(".,;:!?()\"'") in COMMON_ENGLISH for w in words) / len(words)
    warning = None
    if share_english < 0.05:
        warning = ("This text may not be in English. The system was trained on English advertisements, "
                   "so the result below may be unreliable.")
    if len(text) > MAX_CHARS:
        warning = (warning + " " if warning else "") + "The text is very long, so only the first part is analysed."
    return True, None, warning


# ----------------------------------------------------------------------------------------------
# Model loading (cached, so it is downloaded only once per server start)
# ----------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the AI model (first start can take a minute)...")
def load_model():
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID)
    model.eval()
    try:
        with open(hf_hub_download(HF_MODEL_ID, "thresholds.json")) as f:
            thresholds = json.load(f)
    except Exception:
        thresholds = DEFAULT_THRESHOLDS
    return tokenizer, model, thresholds


def fraud_score(text, tokenizer, model, max_length):
    import torch
    enc = tokenizer(clean_text(text[:MAX_CHARS]), truncation=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    return float(torch.softmax(logits, dim=-1)[0, 1])


def decide(score, flags, thresholds):
    """Model tier from the thresholds, plus the red-flag rule (never lowers a verdict)."""
    if score >= thresholds["t_high"]:
        tier = TIERS[2]
    elif score >= thresholds["t_low"]:
        tier = TIERS[1]
    else:
        tier = TIERS[0]
    raised = False
    if tier == TIERS[0] and any(sev == "high" for _, sev in flags):
        tier, raised = TIERS[1], True
    return tier, raised


# ----------------------------------------------------------------------------------------------
# User interface
# ----------------------------------------------------------------------------------------------
EXAMPLE_REAL = ("Software Developer (Python). We are a growing company building payment software for small businesses. "
                "You will design and maintain web services, write automated tests and work with a team of six engineers. "
                "Requirements: two or more years of experience with Python and SQL, a degree in computer science or "
                "equivalent experience, good communication skills. We offer health insurance, a laptop and a learning "
                "budget. Apply through the careers page on our website; interviews are online and in person.")
EXAMPLE_SCAM = ("URGENT HIRING!!! Earn 2,500,000 UGX per month working from home. No experience needed, no interview, "
                "guaranteed job for data entry clerks. To secure your position pay a refundable registration fee of "
                "50,000 UGX via Mobile Money and send your national ID number and bank account details on WhatsApp. "
                "Limited slots, start immediately after payment.")

TIER_STYLE = {
    TIERS[0]: ("#e8f5e9", "#2e7d32", "✅", "This ad looks like a normal job posting. Nothing in the text strongly resembles known scams. "
                                          "Still, always check that the employer is real before sharing documents or paying anything."),
    TIERS[1]: ("#fff8e1", "#ef6c00", "⚠️", "Parts of this ad look like known fake-job patterns. Check the employer carefully before you apply "
                                           "or share any information."),
    TIERS[2]: ("#ffebee", "#c62828", "🚫", "This ad strongly resembles known fake job ads. Do not pay any fee and do not send personal "
                                           "documents or bank details."),
}


def set_example(text):
    st.session_state["ad_text"] = text


def main():
    st.set_page_config(page_title="Fake Job Ad Checker", page_icon="🔍", layout="centered")
    st.title("🔍 Fake Job Ad Checker")
    st.write("Paste a job advertisement below. An AI model will check whether it looks **legitimate**, **suspicious** "
             "or **likely fraudulent**. The result is a warning to help you decide, not proof.")

    st.text_area("Job advertisement", key="ad_text", height=260,
                 placeholder="Paste the full text of the job advertisement here (title, description, requirements, contact details)...")
    c1, c2 = st.columns(2)
    c1.button("Try an example: real-looking ad", on_click=set_example, args=(EXAMPLE_REAL,), use_container_width=True)
    c2.button("Try an example: scam-style ad", on_click=set_example, args=(EXAMPLE_SCAM,), use_container_width=True)
    check = st.button("Check this advertisement", type="primary", use_container_width=True)

    if check:
        text = st.session_state.get("ad_text", "")
        ok, message, warning = validate_input(text)
        if not ok:
            st.error(message)
        else:
            if warning:
                st.warning(warning)
            try:
                tokenizer, model, thresholds = load_model()
                with st.spinner("Analysing..."):
                    score = fraud_score(text, tokenizer, model, int(thresholds.get("max_length", 256)))
            except Exception:
                st.error("Sorry, the analysis service could not be reached. Please try again in a moment.")
                return

            flags = find_red_flags(text)
            tier, raised = decide(score, flags, thresholds)
            bg, colour, icon, advice = TIER_STYLE[tier]
            st.markdown(
                f"<div style='background:{bg};border-left:8px solid {colour};padding:16px;border-radius:8px;'>"
                f"<h2 style='margin:0;color:{colour};'>{icon} {tier}</h2>"
                f"<p style='margin:8px 0 0 0;color:#222;'>{advice}</p></div>", unsafe_allow_html=True)

            st.write("")
            st.write(f"**Risk score: {round(score * 100)} / 100**")
            st.progress(min(max(score, 0.0), 1.0))
            if raised:
                st.info("The AI model alone rated this ad lower, but the ad asks for a payment or sensitive personal "
                        "details, so we raised the result to **Suspicious**.")

            st.subheader("Warning signs found in the text")
            if flags:
                for name, sev in flags:
                    st.markdown(f"- **{name}**: {FLAG_EXPLANATIONS[name]}")
            else:
                st.write("No obvious warning phrases found. This does not guarantee the job is real.")

    with st.expander("How to protect yourself"):
        st.markdown(
            "- **Never pay** to get a job, an interview, training, a visa or a uniform.\n"
            "- Check the company on its **official website** and contact it through details you find yourself.\n"
            "- Be careful with ads that use only WhatsApp, Telegram or a free e-mail address.\n"
            "- Do not send ID, passport or bank details before you have verified the employer.\n"
            "- If something feels too good to be true, it probably is. Ask a trusted person or your university career office.")
    with st.expander("How does this work, and what are its limits?"):
        st.markdown(
            "The tool uses a language model (DistilBERT) fine-tuned on about 16,000 labelled job ads. It turns the "
            "ad into a risk score from 0 to 100 and groups it into three outcomes using two cut-offs chosen on "
            "validation data. It also looks for warning phrases such as fee requests.\n\n"
            "**Limits:** it was trained on English ads, mostly from the United States and collected around 2012-2014, "
            "so it may miss newer or local scam styles and may wrongly flag short ads from small employers. "
            "Only the first part of a long ad is read. **Use the result as a prompt to check, never as proof.** "
            "Pasted text is not stored.")


if __name__ == "__main__":
    main()
