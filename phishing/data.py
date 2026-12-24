"""Dataset validation and group-aware holdout preparation."""
from pathlib import Path
import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split
from .features import MAX_EMAIL_CHARS, FEATURE_NAMES, VOCABULARY

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "training_emails.csv"
LABEL_NAMES = {0: "Safe", 1: "Phishing"}

def load_dataset(path=DATASET_PATH):
    source = pd.read_csv(path, keep_default_na=False)
    if not {"text", "label", "group", *FEATURE_NAMES}.issubset(source.columns):
        raise ValueError("Prepared dataset requires text, label, group and numeric signal columns. Use prepare_dataset.py for the public corpus.")
    source = source.copy()
    source["label"] = pd.to_numeric(source.label, errors="raise")
    if not source.label.isin([0,1]).all():
        raise ValueError("Labels must be 0 or 1.")
    source["label"] = source.label.astype(int)
    source["text"] = source.text.astype(str).str.strip()
    if (source.text.str.len() > MAX_EMAIL_CHARS).any():
        raise ValueError("Dataset contains email text exceeding the size limit.")
    source = source[source.text.str.len() > 0].copy()
    if not source.text.map(lambda s: set(s.split()).issubset(VOCABULARY)).all():
        raise ValueError("Prepared text must use only the generic vocabulary.")
    for name in FEATURE_NAMES:
        source[name] = pd.to_numeric(source[name], errors="raise")
        if not source[name].between(0,10).all() or not (source[name] % 1 == 0).all():
            raise ValueError("Signal counts must be integers in the range 0–10.")
    source = source.drop_duplicates().reset_index(drop=True)
    expected = source.text.map(lambda t: hashlib.sha256(" ".join(sorted(set(t.split()))).encode()).hexdigest()[:24])
    if not source.group.astype(str).eq(expected).all():
        raise ValueError("Prepared group fingerprints do not match text tokens.")
    source["group"] = source.group.astype(str).str.strip()
    if (source.group == "").any():
        raise ValueError("Scenario groups must not be empty.")
    if (source.groupby("group").label.nunique() > 1).any():
        raise ValueError("Each group must have only one label.")
    counts = source.groupby("label").group.nunique()
    if set(counts.index) != {0,1} or min(counts) < 5:
        raise ValueError("At least five distinct groups per class are required.")
    return source[["text",*FEATURE_NAMES,"label","group"]]

def split_dataset(frame, test_size=0.2, seed=42):
    groups = frame[["group","label"]].drop_duplicates().reset_index(drop=True)
    train_ids, test_ids = train_test_split(groups.group.tolist(), test_size=test_size,
                                           random_state=seed, stratify=groups.label.tolist())
    train = frame[frame.group.isin(train_ids)].reset_index(drop=True)
    test = frame[frame.group.isin(test_ids)].reset_index(drop=True)
    return train, test
