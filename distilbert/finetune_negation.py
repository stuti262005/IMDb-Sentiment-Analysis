"""Continue-train IMDb DistilBERT on short negation / litotes examples.

Fixes cases like "didn't hate it" (should be POSITIVE) without a hardcoded rule.
Keeps "didn't like it" NEGATIVE. Mixes in longer replay sentences so the
original IMDb behavior does not collapse.

Run from the project folder after the IMDb model exists:

    .env\\Scripts\\python finetune_negation.py
"""
import random

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

MODEL_DIR = "distilbert_imdb_sentiment"
MAX_LEN = 64  # extra-train texts are short; 64 is enough and much faster
SEED = 42
REPEAT = 16  # give short phrases enough weight vs. the original IMDb prior

# 1 = positive, 0 = negative
NEGATION_EXAMPLES = [
    # litotes / negation of a negative word  ->  POSITIVE
    ("didn't hate it", 1),
    ("I didn't hate it", 1),
    ("I didn't hate the movie", 1),
    ("didn't really hate it", 1),
    ("I didn't hate it at all", 1),
    ("I didn't hate this film", 1),
    ("honestly I didn't hate it", 1),
    ("I didn't hate the film, it was pretty good", 1),
    ("not bad", 1),
    ("wasn't bad", 1),
    ("it wasn't bad", 1),
    ("wasn't terrible", 1),
    ("it wasn't terrible", 1),
    ("didn't get bored", 1),
    ("I didn't get bored", 1),
    ("I didn't get bored watching it", 1),
    ("wasn't awful", 1),
    ("it wasn't awful", 1),
    ("not terrible", 1),
    ("I didn't dislike it", 1),
    ("couldn't hate it", 1),
    ("I wouldn't say I hated it", 1),
    ("it wasn't the worst", 1),
    ("far from terrible", 1),
    ("I expected to hate it but I didn't", 1),
    ("I didn't find it boring", 1),
    ("not boring", 1),
    # negation of a positive word  ->  NEGATIVE
    ("didn't like it", 0),
    ("I didn't like it", 0),
    ("I didn't like the movie", 0),
    ("I didn't like it at all", 0),
    ("didn't enjoy it", 0),
    ("I didn't enjoy the movie", 0),
    ("wasn't good", 0),
    ("it wasn't good", 0),
    ("wasn't great", 0),
    ("not good", 0),
    ("not great", 0),
    ("I couldn't like it", 0),
    # unambiguous anchors
    ("I hated it", 0),
    ("it was terrible", 0),
    ("it was awful", 0),
    ("boring waste of time", 0),
    ("I loved it", 1),
    ("it was great", 1),
    ("really enjoyed it", 1),
    ("highly recommended", 1),
    # "didn't hate" inside a still-negative review
    ("I didn't hate the acting, I hated everything else", 0),
    ("I didn't hate the soundtrack but the movie was terrible", 0),
    ("didn't hate the idea, hated the execution", 0),
]

# Short IMDb-style replay so extra fine-tune does not wipe long-review behavior.
REPLAY_EXAMPLES = [
    (
        "This movie was a complete waste of time. The plot made no sense, "
        "the acting was wooden, and I hated every minute of it.",
        0,
    ),
    (
        "Absolutely loved this film. Great performances, a tight script, "
        "and I would happily watch it again.",
        1,
    ),
    (
        "Boring, slow, and poorly written. One of the worst movies I have seen.",
        0,
    ),
    (
        "A fantastic story with memorable characters. Highly recommended.",
        1,
    ),
    (
        "I wanted to like it but the second half fell apart and I did not enjoy it.",
        0,
    ),
    (
        "Not a masterpiece, but I had a good time and the ending worked for me.",
        1,
    ),
]


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(int(self.labels[i]))
        return item


def build_texts_labels():
    rows = NEGATION_EXAMPLES * REPEAT + REPLAY_EXAMPLES * REPEAT
    random.Random(SEED).shuffle(rows)
    texts, labels = zip(*rows)
    return list(texts), list(labels)


def predict_prob(model, tokenizer, text, device):
    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
        return_tensors="pt",
    ).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(**enc).logits
    return float(torch.softmax(logits, dim=-1)[0, 1].cpu())


def print_probes(model, tokenizer, device, title):
    probes = [
        "didn't hate it",
        "I didn't hate the movie",
        "didn't like it",
        "I hated it",
        "didn't get bored",
        "I loved it",
        "I didn't hate the acting, I hated everything else",
        "not bad",
        "wasn't terrible",
    ]
    print("\n" + title)
    print("-" * 60)
    for text in probes:
        p = predict_prob(model, tokenizer, text, device)
        label = "POSITIVE" if p > 0.5 else "NEGATIVE"
        print(f"{label:8}  P(pos)={p:.4f}  |  {text}")


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_DIR} on {device}...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)

    print_probes(model, tokenizer, device, "Before extra fine-tune")

    texts, labels = build_texts_labels()
    ds = TextDataset(texts, labels, tokenizer)
    loader = DataLoader(ds, batch_size=8, shuffle=True)
    print(f"\nFine-tune examples: {len(ds)}")

    model.to(device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=1e-5)
    epochs = 3
    for epoch in range(epochs):
        total_loss, n = 0.0, 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += out.loss.item() * len(batch["labels"])
            n += len(batch["labels"])
        print(f"epoch {epoch + 1}/{epochs}  loss {total_loss / n:.4f}")

    print_probes(model, tokenizer, device, "After extra fine-tune")

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    print(f"\nSaved updated weights to {MODEL_DIR}")


if __name__ == "__main__":
    main()
