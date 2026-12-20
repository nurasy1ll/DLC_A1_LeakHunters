"""Shared helpers for the DLC Assignment 1 notebooks (team LeakHunters).

Every notebook imports this module, so paths, seeds, the raw-data loader and the
metric definitions are identical everywhere.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths ----
SEED = 42

_cwd = Path.cwd()
ROOT = _cwd.parent if _cwd.name == "notebooks" else _cwd
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
ART = ROOT / "artifacts"
FIG = ART / "figures"
for _p in (DATA_PROC, ART, FIG):
    _p.mkdir(parents=True, exist_ok=True)

# Short day names for the eight CSV files (one file = one capture session).
DAY_NAMES = {
    "Monday-WorkingHours.pcap_ISCX.csv": "Mon",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "Tue",
    "Wednesday-workingHours.pcap_ISCX.csv": "Wed",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "Thu-AM-WebAttacks",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "Thu-PM-Infiltration",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "Fri-AM-Bot",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "Fri-PM-PortScan",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "Fri-PM-DDoS",
}
DAY_ORDER = list(DAY_NAMES.values())

LABEL = "Label"          # original (multi-class) label
TARGET = "y"             # binary target: BENIGN = 0, any attack = 1
META_COLS = ["day", "row_in_file"]


# ---------------------------------------------------------------- seeds ----
def set_seed(seed: int = SEED) -> None:
    """Fix the random seeds of Python, NumPy and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


# ------------------------------------------------------------- raw data ----
RAW_CACHE = DATA_PROC / "raw_combined.parquet"


def load_raw(use_cache: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Load the eight CIC-IDS2017 CSV files into one DataFrame.

    * column names are stripped of leading/trailing spaces,
    * all numeric columns are read as float32 (about 1 GB instead of 2.5 GB),
    * 'day' records the source file and 'row_in_file' the row number inside it,
      so every row can be traced back to the original CSV (used by the split manifest).

    The first call writes a Parquet cache (data/processed/raw_combined.parquet);
    later calls read the cache, which is much faster. The cache is a plain copy of
    the raw data: nothing is cleaned or removed.
    """
    if use_cache and RAW_CACHE.exists():
        df = pd.read_parquet(RAW_CACHE)
        _release_arrow_memory()
        if verbose:
            print(f"Loaded cached raw data: {df.shape[0]:,} rows x {df.shape[1]} columns")
        return df

    files = sorted(DATA_RAW.glob("*.csv"))
    missing = set(DAY_NAMES) - {f.name for f in files}
    if missing:
        raise FileNotFoundError(f"Missing CSV files in {DATA_RAW}: {sorted(missing)}")

    frames = []
    for f in sorted(files, key=lambda p: DAY_ORDER.index(DAY_NAMES[p.name])):
        t0 = time.perf_counter()
        # Read the header first: pandas renames the duplicated ' Fwd Header Length'
        # to ' Fwd Header Length.1', and the dtype mapping must use those names.
        header = pd.read_csv(f, nrows=0, encoding="utf-8", encoding_errors="replace").columns
        dtypes = {c: "float32" for c in header if c.strip() != LABEL}
        part = pd.read_csv(
            f,
            dtype=dtypes,
            encoding="utf-8",
            encoding_errors="replace",  # keep broken bytes visible as U+FFFD for the audit
            low_memory=False,
        )
        part.columns = part.columns.str.strip()
        part["day"] = DAY_NAMES[f.name]
        part["row_in_file"] = np.arange(len(part), dtype="int32")
        frames.append(part)
        if verbose:
            print(f"{f.name:<62} {len(part):>9,} rows  ({time.perf_counter() - t0:5.1f} s)")

    df = pd.concat(frames, ignore_index=True)
    del frames
    df["day"] = pd.Categorical(df["day"], categories=DAY_ORDER)
    df.to_parquet(RAW_CACHE, index=False)
    _release_arrow_memory()
    if verbose:
        print(f"Total: {df.shape[0]:,} rows x {df.shape[1]} columns -> cached to {RAW_CACHE}")
    return df


def _release_arrow_memory() -> None:
    """Give memory that pyarrow keeps after reading/writing Parquet back to the OS (~1.3 GB here)."""
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:
        pass


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All columns except the label and the bookkeeping columns."""
    return [c for c in df.columns if c not in (LABEL, TARGET, *META_COLS)]


def row_hashes(X: pd.DataFrame) -> np.ndarray:
    """64-bit hash of every row (values only, index ignored)."""
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


# ------------------------------------------------------------ splits I/O ----
def load_split(name: str) -> pd.DataFrame:
    """Load a cleaned split ('train', 'val' or 'test') written by notebook 02."""
    df = pd.read_parquet(DATA_PROC / f"{name}.parquet")
    _release_arrow_memory()
    return df


def load_features() -> list[str]:
    return json.loads((ART / "features.json").read_text())


def xy(df: pd.DataFrame, features: list[str]):
    return df[features], df[TARGET].to_numpy()


# --------------------------------------------------------- preprocessing ----
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class MedianImputer(TransformerMixin, BaseEstimator):
    """Replace NaN with the per-column median learned in fit().

    Gives the same result as SimpleImputer(strategy="median"), but the medians are
    computed one column at a time. SimpleImputer needs about four times the size of
    the data in RAM on millions of rows; this needs almost nothing extra.
    copy=False fills a float32 NumPy array in place (no second copy of the data).
    """

    def __init__(self, copy: bool = True):
        self.copy = copy

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = np.asarray(X, dtype=np.float32)
        self.n_features_in_ = X.shape[1]
        stats = np.empty(X.shape[1], dtype=np.float64)
        for j in range(X.shape[1]):
            col = X[:, j]
            col = col[~np.isnan(col)]
            stats[j] = float(np.median(col)) if col.size else 0.0  # all-NaN column -> 0
        self.statistics_ = stats
        return self

    def transform(self, X):
        X = np.array(X, dtype=np.float32, copy=True) if self.copy else np.asarray(X, dtype=np.float32)
        for j in range(X.shape[1]):
            col = X[:, j]
            nan = np.isnan(col)
            if nan.any():
                col[nan] = self.statistics_[j]
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return getattr(self, "feature_names_in_", np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object))


# --------------------------------------------------------------- metrics ----
def best_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    """Decision threshold that maximises F1 (used on the VALIDATION set only)."""
    from sklearn.metrics import precision_recall_curve

    p, r, t = precision_recall_curve(y_true, score)
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(t[np.argmax(f1[:-1])])


def binary_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """PR-AUC, ROC-AUC and threshold-dependent metrics of a score vector."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_true = np.asarray(y_true).astype(bool)
    pred = np.asarray(score) >= threshold
    tp = int(np.sum(pred & y_true))
    fp = int(np.sum(pred & ~y_true))
    fn = int(np.sum(~pred & y_true))
    tn = int(np.sum(~pred & ~y_true))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "PR-AUC": float(average_precision_score(y_true, score)),
        "ROC-AUC": float(roc_auc_score(y_true, score)),
        "F1": f1,
        "Precision": precision,
        "Recall": recall,
        "FPR": fp / (fp + tn) if fp + tn else 0.0,
        "Accuracy": (tp + tn) / len(y_true),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "threshold": float(threshold),
    }


# --------------------------------------------------------------- timing ----
def time_per_10k(predict_fn, X, repeats: int = 5) -> float:
    """Median wall time (ms) to score 10,000 flows with predict_fn."""
    X10 = X[:10_000]
    predict_fn(X10)  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X10)
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float))


def load_json(path: Path):
    return json.loads(path.read_text())


def hardware_info() -> dict:
    import platform

    info = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    try:
        import psutil

        info["ram_GB"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    return info
