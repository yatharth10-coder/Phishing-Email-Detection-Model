# Dataset attribution and transformation

Source: **Phishing Email Detection** by Cyber Cop (subhajournal) on Kaggle, mirrored by zefang-liu on Hugging Face.

- Original: https://www.kaggle.com/datasets/subhajournal/phishingemails
- Mirror and license declaration: https://huggingface.co/datasets/zefang-liu/phishing-email-dataset
- Source file: Phishing_Email.csv, SHA-256 18ef4fff1acb8986f0ab01e83ede6025420c829656af5a377560fce17e153b97
- Mirror-declared dataset license: GNU LGPL 3.0. License texts are included alongside this file. This attribution applies to the derived corpus, not a claim of ownership of the original emails.

The training_emails.csv file is a **modified, privacy-minimized feature representation**, not the original dataset. The preprocessing script prepare_dataset.py extracts bounded generic vocabulary counts, sorts them alphabetically, extracts capped structural URL / keyword counts, maps source labels, discards missing/oversize/no-vocabulary rows, discards mixed-label fingerprint groups, and deduplicates identical feature records. The accompanying metadata records the exact processing counts and source/derived SHA-256 hashes.

No raw email bodies, raw links, email addresses or arbitrary identifiers are intentionally retained. Common allowlisted words can occur in personal contexts, and this transformation should not be treated as a formal anonymization guarantee. Raw source emails should not be uploaded to your GitHub repository.

The derived corpus is provided under the source's declared LGPL-3.0 terms, with CORPUS-LGPL-3.0.txt and CORPUS-GPL-3.0.txt. The preprocessing source is supplied in the repository. Visit the dataset card and original source for the upstream terms and attribution.

To reproduce the artifact, download the original CSV from its source (outside the repository), then run:

```bash
python prepare_dataset.py /path/to/Phishing_Email.csv
```

The default output is data/training_emails.csv with a corresponding dataset_metadata.json. The original raw CSV is not needed for ordinary training or inference.
