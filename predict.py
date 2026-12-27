"""Score new URLs or new log blocks with the saved models.

    python predict.py redteam_urls.csv redteam_scored.csv

The input is a CSV with a column `url` (strings) or a column `events` (for example "E5 E22 E5 E11").
The output has the same rows and two new columns: score (0 to 1) and alert (0 or 1).
URLs are only read as text. They are never opened.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"
PAD, UNK = 0, 1


class CharCNN(nn.Module):
    """Same model as in part1_phishing.ipynb."""

    def __init__(self, vocab_size, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.conv = nn.Conv1d(emb, filters, kernel)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(filters, 1)

    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.fc(self.drop(h.max(dim=2).values)).squeeze(1)


class LogRNN(nn.Module):
    """Same model as in part2_logs.ipynb."""

    def __init__(self, vocab_size, emb=16, hidden=64, cell="LSTM"):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.rnn = getattr(nn, cell)(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, state = self.rnn(packed)
        last = state[0] if isinstance(state, tuple) else state
        return self.fc(last[-1]).squeeze(1)


def encode(items, stoi, L):
    """Turn strings or event lists into padded number matrices. Only the first L symbols are kept."""
    X = np.zeros((len(items), L), dtype=np.int64)
    n = np.ones(len(items), dtype=np.int64)
    for row, item in enumerate(items):
        ids = [stoi.get(s, UNK) for s in item[:L]]
        X[row, :len(ids)] = ids
        n[row] = max(len(ids), 1)
    return torch.from_numpy(X), torch.from_numpy(n)


def run(model, *tensors, batch=2048):
    model.eval()
    with torch.no_grad():
        logits = [model(*(t[i:i + batch] for t in tensors)) for i in range(0, len(tensors[0]), batch)]
    return torch.sigmoid(torch.cat(logits)).numpy()


def score_urls(urls):
    ck = torch.load(MODELS / "cnn.pt", weights_only=True)
    model = CharCNN(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    X, _ = encode([str(u).strip() for u in urls], ck["stoi"], ck["L"])
    return run(model, X), ck["threshold"]


def score_events(rows):
    ck = torch.load(MODELS / "rnn.pt", weights_only=True)
    model = LogRNN(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    X, n = encode([re.findall(r"E\d+", str(r)) for r in rows], ck["stoi"], ck["L"])
    return run(model, X, n), ck["threshold"]


def main():
    ap = argparse.ArgumentParser(description="Score URLs or log blocks from a CSV file.")
    ap.add_argument("input", help="CSV with a column `url` or `events`")
    ap.add_argument("output", nargs="?", help="where to save the result (default: <input>_scored.csv)")
    args = ap.parse_args()

    df = pd.read_csv(args.input, keep_default_na=False)
    column = {c.strip().lower(): c for c in df.columns}
    if "url" in column:
        score, threshold = score_urls(df[column["url"]])
    elif "events" in column:
        score, threshold = score_events(df[column["events"]])
    else:
        raise SystemExit("The CSV needs a column named `url` or `events`.")

    df["score"] = np.round(score, 6)
    df["alert"] = (score >= threshold).astype(int)
    out = args.output or str(Path(args.input).with_suffix("")) + "_scored.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} rows scored, {df.alert.sum()} alerts (threshold {threshold:.4f}) -> {out}")


if __name__ == "__main__":
    main()
