# DLC Assignment 2: Operation Night Shift

Team LeakHunters. Two detectors for a security operations centre: a character-level CNN for phishing URLs and an LSTM for anomalous HDFS log blocks.

## Set up

Python 3.12 or newer (the pinned numpy needs it).

```
python -m venv .venv
.venv\Scripts\activate          (Linux and macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Put the four dataset files into `data/` (links are in `data/README.md`).

## Run order

1. `part1_phishing.ipynb` trains the TF-IDF baseline and the CNN and scores the red-team URLs.
2. `part2_logs.ipynb` trains the count baseline and the LSTM and runs the order test.
3. `part3_handover.ipynb` runs `predict.py` on both kinds of input and calculates the forecast.

Everything runs on a CPU with seed 42 (about 4 minutes for Part 1 and 3 minutes for Part 2 on two cores). Another operating system or PyTorch build can change the last digits of the scores. `manifests/` holds SHA-256 hashes of the datasets and of the splits, so a repeated run can be checked against ours.

## Score new data

```
python predict.py input.csv output.csv
```

`input.csv` needs a column `url` or a column `events` (for example `E22 E5 E5 E26`). The output has two more columns: `score` (0 to 1) and `alert` (0 or 1, using the threshold chosen on validation).

The saved models are in `models/`, so `predict.py` works without training and without the datasets.

URLs are treated as text only. No code in this repository opens or resolves them.
