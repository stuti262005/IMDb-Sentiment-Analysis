# ── Load and Predict — No retraining needed ──────────────────
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import os

def custom_standardization(input_data):
    x = tf.strings.lower(input_data)
    x = tf.strings.regex_replace(x, r"<br\s*/?>", " ")
    # Curly quotes: didn't / wasn't otherwise never become "did not" / "was not"
    x = tf.strings.regex_replace(x, "[\u2018\u2019\u201B`]", "'")
    x = tf.strings.regex_replace(x, "can't", "cannot")
    x = tf.strings.regex_replace(x, "won't", "will not")
    x = tf.strings.regex_replace(x, "n't", " not")
    gap = r"\s+(?:a|an|the)?\s*(?:very|really|so|too|that)?\s*"
    # Flip negated sentiment onto strong unigrams the current model already knows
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

print("Loading model...")

# Load the base model
model = keras.models.load_model("sentiment_model_negation2.keras")

# Rebuild the vectorization layer and load its config
vectorize_layer = layers.TextVectorization(
    max_tokens=5000,
    output_mode="int",
    output_sequence_length=400,
    standardize=custom_standardization,
)

# Load saved vocabulary
with open("vectorizer_vocab_negation2.pkl", "rb") as f:
    vocab = pickle.load(f)
vectorize_layer.set_vocabulary(vocab)

# Build export model with vectorizer included
export_model = keras.Sequential([
    vectorize_layer,
    model,
    layers.Activation("linear"),
])

print("Model loaded successfully!")
print("="*60)
print("   SENTIMENT CLASSIFIER — IMDb Movie Review")
print("="*60)

def predict_sentiment(review_text):
    prediction = export_model.predict(tf.constant([review_text]), verbose=0)[0][0]
    confidence  = prediction if prediction > 0.5 else 1 - prediction
    sentiment   = "POSITIVE" if prediction > 0.5 else "NEGATIVE"
    print(f"\nReview    : {review_text[:80]}...")
    print(f"Sentiment : {sentiment}")
    print(f"Confidence: {confidence * 100:.1f}%")
    print(f"Raw Score : {prediction:.4f}")
    print("-" * 60)

while True:
    user_input = input("\nEnter a movie review (or type 'quit' to exit):\n> ")
    if user_input.lower() in ["quit", "exit", "q"]:
        print("Exiting. Goodbye!")
        break
    if len(user_input.strip()) == 0:
        print("Please enter some text.")
        continue
    predict_sentiment(user_input)
