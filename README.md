# DLC Assignment 1 — Leakage-Free Data Preparation and MLP-Based Intrusion Detection

**Team LeakHunters** · Deep Learning in Cybersecurity (DLC) · Astana IT University

Binary intrusion detection on **CIC-IDS2017** (BENIGN = 0, any attack = 1) with a leakage-free pipeline: data audit → cleaning and deduplication → stratified 70/15/15 split → logistic regression, gradient boosting and a PyTorch MLP → one-time evaluation on an untouched test set → naive (leaky) vs clean pipeline comparison.

## Team

| Member | GitHub | Main tasks |
|---|---|---|
| Nurassyl Alibekuly | Krasachick | TBD |
| TBD | TBD | TBD |
| TBD | TBD | TBD |

## Repository structure

```
DLC_A1_LeakHunters/
├── data/                         # dataset (git-ignored, never committed)
│   ├── raw/                      # the eight CIC-IDS2017 CSV files
│   └── processed/                # cleaned splits written by notebook 02
├── notebooks/
│   ├── 01_audit.ipynb            # Task 1: data audit
│   ├── 02_cleaning_splits.ipynb  # Task 2: cleaning, leakage-free splits
│   ├── 03_baselines.ipynb        # Task 3: logistic regression, gradient boosting
│   ├── 04_mlp.ipynb              # Task 4: PyTorch MLP
│   ├── 05_evaluation.ipynb       # Task 5: test-set evaluation, error analysis
│   └── 06_leakage.ipynb          # Task 6: naive vs clean pipeline
├── artifacts/                    # split manifest, fitted pipeline, checkpoints
├── requirements.txt
└── README.md
```

## Data

The dataset is **not** stored in this repository (course rule).

1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page (folder `CIC-IDS-2017/CSVs`). Do not use `GeneratedLabelledFlows.zip` or the PCAPs.
2. Verify the archive:
   - Linux / macOS: `md5sum -c MachineLearningCSV.md5`
   - Windows PowerShell: `Get-FileHash MachineLearningCSV.zip -Algorithm MD5`, then compare with the hash in `MachineLearningCSV.md5`
3. Unzip and put the eight CSV files into `data/raw/`.

## Setup

```bash
git clone https://github.com/Krasachick/DLC_A1_LeakHunters.git
cd DLC_A1_LeakHunters
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer. A CPU is enough; 16 GB RAM recommended (8 GB minimum).

## How to run

Run the notebooks in order `01` → `06`, each with **Kernel → Restart & Run All**. Notebook `02` writes the cleaned splits to `data/processed/` and the split manifest and fitted preprocessing pipeline to `artifacts/`; notebooks `03`–`06` load them.

## Reproducibility

| Item | Value |
|---|---|
| Random seed | 42 (NumPy, PyTorch, scikit-learn), set in the first cell of every notebook |
| MLP seeds (final configuration) | TBD |
| Split manifest | `artifacts/split_manifest.csv.gz` |
| Hardware | TBD |
| Expected run time | TBD |
| Package versions | `requirements.txt` (pinned with `pip freeze` before submission) |

## Use of AI tools

Generative AI (Claude, Anthropic) was used for planning, code assistance and explanations. All code was run and all results were checked by the team. Details are disclosed in Appendix B of the report.
