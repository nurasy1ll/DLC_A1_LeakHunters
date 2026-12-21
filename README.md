# DLC Assignment 1 — Leakage-Free Data Preparation and MLP-Based Intrusion Detection

**Team LeakHunters** · Deep Learning in Cybersecurity (DLC) · Astana IT University

Binary intrusion detection on **CIC-IDS2017** (BENIGN = 0, any attack = 1) with a leakage-free pipeline: data audit → cleaning and deduplication → stratified 70/15/15 split → logistic regression, gradient boosting and a PyTorch MLP → one-time evaluation on an untouched test set → naive (leaky) vs clean pipeline comparison.

## Team

| Member | GitHub | Main tasks |
|---|---|---|
| Nurassyl Alibekuly | nurasy1ll | TBD |
| Dinmukhamed Bauyrzhanov | dimashbauyrzhanov2006-eng | TBD |
| Turzhan Darkhan | turzhandarhan-hash | TBD |

## Repository structure

```
DLC_A1_LeakHunters/
├── data/                         # dataset (git-ignored, never committed)
│   ├── raw/                      # the eight CIC-IDS2017 CSV files
│   └── processed/                # Parquet cache and cleaned splits (written by the notebooks)
├── notebooks/
│   ├── common.py                 # shared paths, seed, data loader, metrics, MedianImputer
│   ├── 01_audit.ipynb            # Task 1: data audit
│   ├── 02_cleaning_splits.ipynb  # Task 2: cleaning, leakage-free splits, preprocessing pipeline
│   ├── 03_baselines.ipynb        # Task 3: logistic regression, gradient boosting
│   ├── 04_mlp.ipynb              # Task 4: PyTorch MLP (own training loop, 3 seeds)
│   ├── 05_evaluation.ipynb       # Task 5: test-set evaluation, error analysis
│   └── 06_leakage.ipynb          # Task 6: naive vs clean pipeline
├── artifacts/                    # split manifest, fitted pipeline, models, result tables, figures
├── requirements.txt
└── README.md
```

## Data

The dataset is **not** stored in this repository (course rule).

1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page (folder `CIC-IDS-2017/CSVs`). Do not use `GeneratedLabelledFlows.zip` or the PCAPs.
2. Verify the archive:
   - Linux / macOS: `md5sum -c MachineLearningCSV.md5`
   - Windows PowerShell: `Get-FileHash MachineLearningCSV.zip -Algorithm MD5`, then compare with the hash in `MachineLearningCSV.md5`
3. Unzip and put the eight CSV files directly into `data/raw/`.

No rows were removed from the archive before the notebooks: the full data set is used.

## Setup

```bash
git clone https://github.com/nurasy1ll/DLC_A1_LeakHunters.git
cd DLC_A1_LeakHunters
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer (developed with Python 3.14). A CPU is enough. 8 GB RAM minimum, 16 GB recommended.

## How to run

Start Jupyter from the repository root and run the notebooks **in order**, each with **Run → Restart Kernel and Run All Cells**:

```bash
jupyter lab
```

`01` → `02` → `03` → `04` → `05` → `06`. Every notebook saves what the next one needs:

| Notebook | Reads | Writes |
|---|---|---|
| 01 | `data/raw/*.csv` | `data/processed/raw_combined.parquet` (cache of the raw data), audit tables |
| 02 | raw cache | `data/processed/{train,val,test}.parquet`, `artifacts/split_manifest.csv.gz`, `artifacts/preprocess_pipeline.joblib` |
| 03 | splits + pipeline | `artifacts/model_logreg.joblib`, `artifacts/model_hgb.joblib` |
| 04 | splits + pipeline | `artifacts/mlp_seed{42,43,44}.pt` |
| 05 | all models | `artifacts/t5_test_results.json` (the **only** use of the test set) |
| 06 | raw cache + results of 03 and 05 | `artifacts/t6_leakage.json` |

Alternatively, from the command line (from the `notebooks` folder):

```bash
jupyter nbconvert --to notebook --execute --inplace 01_audit.ipynb
# ... then 02 to 06 in the same way
```

## Reproducibility

| Item | Value |
|---|---|
| Random seed | 42 for Python, NumPy, PyTorch and scikit-learn (`common.set_seed`, first cell of every notebook) |
| MLP seeds (final configuration) | 42, 43, 44 |
| Split | stratified by the original label, 70 / 15 / 15, seed 42 |
| Split manifest | `artifacts/split_manifest.csv.gz` (source file, row number in that CSV, split) |
| Package versions | `requirements.txt` (pinned) |
| Hardware used for the reported results | TBD (fill in: CPU, cores, RAM, OS) |
| Expected run time | about 15–20 min for all six notebooks on a laptop CPU (reference: 18 min on 2 vCPU / 8 GB RAM) |
| Peak memory | at most about 4.5 GB per notebook (close other heavy programs on an 8 GB machine) |

Measured on the reference machine (2 vCPU, 8 GB RAM, Linux): 01 ≈ 1 min (first run reads the CSVs), 02 < 1 min, 03 ≈ 5 min, 04 ≈ 8 min, 05 < 1 min, 06 ≈ 3 min.

## Use of AI tools

Generative AI (Claude, Anthropic) was used for planning, code assistance and explanations. All code was run and all results were checked by the team. Details are disclosed in Appendix B of the report.
