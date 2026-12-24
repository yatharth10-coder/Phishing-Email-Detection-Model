"""Convert the original public CSV into an offline, privacy-minimized feature dataset.

Usage: python prepare_dataset.py /path/to/Phishing_Email.csv
No network access, email or URL requests are made by this script.
"""
import argparse
from pathlib import Path
import hashlib
import json
import pandas as pd
from phishing.features import feature_record, MAX_EMAIL_CHARS, FEATURE_NAMES

SOURCE_SHA = "18ef4fff1acb8986f0ab01e83ede6025420c829656af5a377560fce17e153b97"
ROOT = Path(__file__).resolve().parent
def prepare(source, destination):
    source = Path(source)
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle,"sha256").hexdigest()
    raw = pd.read_csv(source, usecols=["Email Text","Email Type"], low_memory=False)
    raw_count = len(raw)
    missing = raw["Email Text"].isna() | raw["Email Text"].fillna("").astype(str).str.strip().eq("")
    long = raw["Email Text"].fillna("").astype(str).str.len() > MAX_EMAIL_CHARS
    labels = raw["Email Type"].map({"Safe Email":0,"Phishing Email":1})
    eligible = raw[~missing & ~long & labels.notna()].copy()
    eligible["label"] = labels.loc[eligible.index].astype(int)
    rows = []
    for text,label in zip(eligible["Email Text"],eligible.label):
        record=feature_record(str(text))
        # Discard records with no lexical content; keep generic bag as a grouped signature.
        if not record["text"]:
            continue
        group = hashlib.sha256(" ".join(sorted(set(record["text"].split()))).encode()).hexdigest()[:24]
        rows.append({**record,"label":int(label),"group":group})
    data=pd.DataFrame(rows, columns=["text",*FEATURE_NAMES,"label","group"])
    no_vocab = len(eligible)-len(data)
    conflicting = data.groupby("group").label.nunique()
    ambiguous = set(conflicting[conflicting>1].index)
    ambiguous_rows = int(data.group.isin(ambiguous).sum())
    data=data[~data.group.isin(ambiguous)].copy()
    prior=len(data)
    # Retain varying count vectors in the same group; remove exact prepared duplicates.
    data=data.drop_duplicates().reset_index(drop=True)
    duplicates=prior-len(data)
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    data.to_csv(destination,index=False)
    with destination.open("rb") as handle: prepared_digest=hashlib.file_digest(handle,"sha256").hexdigest()
    metadata={"source":"Cyber Cop / Phishing Email Detection (Kaggle); zefang-liu mirror (Hugging Face)",
        "source_url":"https://huggingface.co/datasets/zefang-liu/phishing-email-dataset",
        "source_sha256":digest,"matches_documented_source":digest==SOURCE_SHA,
        "source_license":"LGPL-3.0 (mirror's declared license)",
        "source_records":raw_count,"excluded_missing_blank":int(missing.sum()),
        "excluded_oversize":int((long & ~missing).sum()),"excluded_other_label":int((labels.isna() & ~missing & ~long).sum()),
        "excluded_no_generic_vocabulary":no_vocab,"excluded_conflicting_group_rows":ambiguous_rows,
        "excluded_exact_feature_duplicates":duplicates,"prepared_records":len(data),
        "prepared_groups":int(data.group.nunique()),
        "prepared_labels":{"Safe":int((data.label==0).sum()),"Phishing":int((data.label==1).sum())},
        "prepared_sha256":prepared_digest,"grouping":"Hash of generic token presence set (count-insensitive); entire mixed-label groups removed; same group never crosses split.",
        "privacy":"No raw email bodies or raw URL/email addresses intentionally retained. Generic allowlisted sorted tokens and capped numeric features only; group hash derives from generic token presence. Not a formal anonymization guarantee."}
    destination.with_name("dataset_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return metadata

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--output",type=Path,default=ROOT/"data"/"training_emails.csv")
    a=p.parse_args()
    print(json.dumps(prepare(a.source,a.output),indent=2))
