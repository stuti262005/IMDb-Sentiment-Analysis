# ── DistilBERT IMDb sentiment (PyTorch) — separate from the LSTM predict.py ──
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

MODEL_DIR = "finetuned_distilbert_imdb_sentiment"
MAX_LEN = 256

print("Loading DistilBERT model...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()
print("Model loaded successfully!")
print("=" * 60)
print("   DISTILBERT SENTIMENT CLASSIFIER — IMDb Movie Review")
print("=" * 60)


def predict_sentiment(review_text):
    encodings = tokenizer(
        review_text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        logits = model(**encodings).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    prediction = float(probs[1])  # P(positive)
    confidence = prediction if prediction > 0.5 else 1 - prediction
    sentiment = "POSITIVE" if prediction > 0.5 else "NEGATIVE"
    # if 0.35 < prediction < 0.65:
    #     sentiment = "UNCERTAIN"
    # elif prediction >= 0.65:
    #     sentiment = "POSITIVE"
    # else:
    #     sentiment = "NEGATIVE"
    print(f"\nReview    : {review_text[:80]}...")
    print(f"Sentiment : {sentiment}")
    print(f"Confidence: {confidence * 100:.1f}%")
    print(f"Raw Score : {prediction:.4f}  (P(positive); >0.5 = POSITIVE)")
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