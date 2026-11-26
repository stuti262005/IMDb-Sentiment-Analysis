import os
import pickle
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# Set page configuration
st.set_page_config(
    page_title="IMDb Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Multi-Model IMDb Sentiment Analysis & Negation Benchmark")
st.markdown(
    """
    Compare how different architectures—from a **baseline BiLSTM** to **Fine-Tuned DistilBERT**—handle 
    sentiment classification, specifically on tricky linguistic edge cases like **litotes & negation**.
    """
)

# ── Sidebar Configuration & Model Selection ──────────────────────────────
st.sidebar.header("⚙️ Settings")
model_choice = st.sidebar.selectbox(
    "Choose Model to Run:",
    [
        "Compare All Models Side-by-Side",
        "1. BiLSTM (Baseline)",
        "2. BiLSTM (Regex Negation)",
        "3. DistilBERT (Standard)",
        "4. DistilBERT (Fine-Tuned Negation)",
    ],
)

# ── Custom Standardization for Folder 2 (BiLSTM Negation) ────────────────
def custom_standardization(input_data):
    x = tf.strings.lower(input_data)
    x = tf.strings.regex_replace(x, r"<br\s*/?>", " ")
    x = tf.strings.regex_replace(x, "[\u2018\u2019\u201B`]", "'")
    x = tf.strings.regex_replace(x, "can't", "cannot")
    x = tf.strings.regex_replace(x, "won't", "will not")
    x = tf.strings.regex_replace(x, "n't", " not")
    gap = r"\s+(?:a|an|the)?\s*(?:very|really|so|too|that)?\s*"
    x = tf.strings.regex_replace(
        x,
        r"\b(not|never|no|cannot)" + gap + r"(bad|terrible|awful|poor|horrible|worst|boring|bored|dull)\b",
        "good",
    )
    x = tf.strings.regex_replace(
        x,
        r"\b(not|never|no|cannot)" + gap + r"(good|great|excellent|amazing|wonderful|best|fine|interesting)\b",
        "bad",
    )
    x = tf.strings.regex_replace(
        x,
        r"\b(not|never|no|cannot)" + gap + r"(like|liked|love|loved|enjoy|enjoyed)\b",
        "hate",
    )
    x = tf.strings.regex_replace(
        x,
        r"\b(not|never|no|cannot)" + gap + r"(hate|hated|dislike|disliked)\b",
        "love",
    )
    x = tf.strings.regex_replace(x, r"\b(not|never|no|cannot)\s+(\w+)", r"\1_\2")
    x = tf.strings.regex_replace(x, r"[^a-z0-9_\s]", "")
    return x

# ── Cached Model Loaders ─────────────────────────────────────────────────
@st.cache_resource
def load_bilstm_baseline():
    model_path = os.path.join("bilstm_without_negation", "sentiment_model.keras")
    vocab_path = os.path.join("bilstm_without_negation", "vectorizer_vocab.pkl")
    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        return None
    model = keras.models.load_model(model_path)
    vec = layers.TextVectorization(max_tokens=5000, output_mode="int", output_sequence_length=400)
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    vec.set_vocabulary(vocab)
    export = keras.Sequential([vec, model, layers.Activation("linear")])
    return export

@st.cache_resource
def load_bilstm_negation():
    model_path = os.path.join("bilstm_negation", "sentiment_model_negation2.keras")
    vocab_path = os.path.join("bilstm_negation", "vectorizer_vocab_negation2.pkl")
    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        return None
    model = keras.models.load_model(model_path)
    vec = layers.TextVectorization(
        max_tokens=5000, output_mode="int", output_sequence_length=400, standardize=custom_standardization
    )
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    vec.set_vocabulary(vocab)
    export = keras.Sequential([vec, model, layers.Activation("linear")])
    return export

@st.cache_resource
def load_distilbert_standard():
    # Load from local folder if exists; otherwise download from Hugging Face Hub
    local_dir = os.path.join("distilbert", "distilbert_imdb_sentiment")
    model_identifier = local_dir if os.path.exists(local_dir) else "stuti26/distilbert-imdb-base"
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = DistilBertTokenizerFast.from_pretrained(model_identifier)
        model = DistilBertForSequenceClassification.from_pretrained(model_identifier).to(device)
        model.eval()
        return tokenizer, model
    except Exception as e:
        st.error(f"Error loading DistilBERT Base ({model_identifier}): {e}")
        return None, None

@st.cache_resource
def load_distilbert_finetuned():
    # Load from local folder if exists; otherwise download from Hugging Face Hub
    local_dir = os.path.join("finetune_distilbert", "finetuned_distilbert_imdb_sentiment")
    model_identifier = local_dir if os.path.exists(local_dir) else "stuti26/distilbert-imdb-finetuned-negation"
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = DistilBertTokenizerFast.from_pretrained(model_identifier)
        model = DistilBertForSequenceClassification.from_pretrained(model_identifier).to(device)
        model.eval()
        return tokenizer, model
    except Exception as e:
        st.error(f"Error loading DistilBERT Fine-Tuned ({model_identifier}): {e}")
        return None, None

# ── Inference Helper Functions ───────────────────────────────────────────
def predict_tf(model, text):
    pred = float(model.predict(tf.constant([text]), verbose=0)[0][0])
    label = "POSITIVE" if pred > 0.5 else "NEGATIVE"
    conf = pred if pred > 0.5 else 1.0 - pred
    return label, conf, pred

def predict_hf(tokenizer, model, text):
    device = next(model.parameters()).device
    enc = tokenizer(text, truncation=True, padding="max_length", max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**enc).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    p_pos = float(probs[1])
    label = "POSITIVE" if p_pos > 0.5 else "NEGATIVE"
    conf = p_pos if p_pos > 0.5 else 1.0 - p_pos
    return label, conf, p_pos

# ── UI Input Area (with Session State for immediate update) ───────────────
st.subheader("📝 Enter Movie Review")

presets = {
    "1. Litotes Positive: 'didn't hate'": "I didn't hate the movie, in fact it was pretty good.",
    "2. Litotes Positive: 'not bad'": "The film was not bad, surprisingly engaging.",
    "3. Negated Positive: 'not good'": "This was not good at all, completely disappointing.",
    "4. Multi-Clause Contrast": "I didn't hate the acting, but the story was terrible.",
    "5. Unambiguous Positive": "An absolute masterpiece with incredible performances!",
    "Custom Review (Type Below)": "",
}

selected_preset = st.selectbox(
    "Choose a preset test case (or choose 'Custom Review'):",
    list(presets.keys()),
    index=0,
)

# Auto-update text area when dropdown changes
if "current_preset" not in st.session_state or st.session_state.current_preset != selected_preset:
    st.session_state.current_preset = selected_preset
    st.session_state.review_input = presets[selected_preset]

review_text = st.text_area(
    "Review text (you can edit or type your own review here):",
    key="review_input",
    height=120,
)

col1, col2 = st.columns([1, 5])
with col1:
    run_btn = st.button("🚀 Analyze Sentiment", type="primary")

# ── Display Prediction Results ───────────────────────────────────────────
def render_card(title, label, conf, raw_score, note=""):
    color = "#28a745" if label == "POSITIVE" else "#dc3545"
    emoji = "😊" if label == "POSITIVE" else "😞"
    st.markdown(
        f"""
        <div style="border: 1px solid #444; border-radius: 10px; padding: 16px; margin-bottom: 12px; background-color: #1e1e1e;">
            <h4 style="margin: 0 0 8px 0; color: #fff;">{title}</h4>
            <h2 style="margin: 0; color: {color};">{emoji} {label}</h2>
            <p style="margin: 4px 0; color: #bbb;">Confidence: <b>{conf * 100:.1f}%</b> | P(Pos): <b>{raw_score:.4f}</b></p>
            <small style="color: #888;">{note}</small>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(conf, 0.0), 1.0))

if run_btn or review_text.strip():
    if run_btn:
        final_text = review_text.strip()
        if not final_text:
            st.warning("Please enter a movie review first.")
        else:
            st.markdown("---")
            st.subheader("🔍 Prediction Results")

            if model_choice == "Compare All Models Side-by-Side":
                cols = st.columns(4)

                # Model 1
                with cols[0]:
                    with st.spinner("Running BiLSTM Baseline..."):
                        m1 = load_bilstm_baseline()
                        if m1 is not None:
                            l1, c1, r1 = predict_tf(m1, final_text)
                            render_card("1. BiLSTM (Baseline)", l1, c1, r1, "Trained from scratch. Lacks explicit negation handling.")
                        else:
                            st.info("BiLSTM Baseline weights not found.")

                # Model 2
                with cols[1]:
                    with st.spinner("Running BiLSTM Negation..."):
                        m2 = load_bilstm_negation()
                        if m2 is not None:
                            l2, c2, r2 = predict_tf(m2, final_text)
                            render_card("2. BiLSTM (Regex)", l2, c2, r2, "Uses custom regex flipping before tokenization.")
                        else:
                            st.info("BiLSTM Negation weights not found.")

                # Model 3
                with cols[2]:
                    with st.spinner("Running DistilBERT Standard..."):
                        t3, m3 = load_distilbert_standard()
                        if m3 is not None:
                            l3, c3, r3 = predict_hf(t3, m3, final_text)
                            render_card("3. DistilBERT (Base)", l3, c3, r3, "Fine-tuned on standard IMDb reviews.")
                        else:
                            st.info("Standard DistilBERT model could not be loaded.")

                # Model 4
                with cols[3]:
                    with st.spinner("Running DistilBERT Fine-Tuned..."):
                        t4, m4 = load_distilbert_finetuned()
                        if m4 is not None:
                            l4, c4, r4 = predict_hf(t4, m4, final_text)
                            render_card("4. DistilBERT (Fine-Tuned)", l4, c4, r4, "Stage 2 fine-tuned with contrastive litotes & replay.")
                        else:
                            st.info("Fine-Tuned DistilBERT model could not be loaded.")

            elif model_choice == "1. BiLSTM (Baseline)":
                m = load_bilstm_baseline()
                if m:
                    l, c, r = predict_tf(m, final_text)
                    render_card("BiLSTM Baseline", l, c, r)
                else:
                    st.error("Weights not found.")

            elif model_choice == "2. BiLSTM (Regex Negation)":
                m = load_bilstm_negation()
                if m:
                    l, c, r = predict_tf(m, final_text)
                    render_card("BiLSTM with Regex Negation", l, c, r)
                else:
                    st.error("Weights not found.")

            elif model_choice == "3. DistilBERT (Standard)":
                t, m = load_distilbert_standard()
                if m:
                    l, c, r = predict_hf(t, m, final_text)
                    render_card("DistilBERT Standard", l, c, r)
                else:
                    st.error("Model not found.")

            elif model_choice == "4. DistilBERT (Fine-Tuned Negation)":
                t, m = load_distilbert_finetuned()
                if m:
                    l, c, r = predict_hf(t, m, final_text)
                    render_card("DistilBERT Fine-Tuned Negation", l, c, r)
                else:
                    st.error("Model not found.")
