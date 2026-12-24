# Phishing Email Detection Model

A Python and Scikit-learn email-security mini project that classifies email text as **Phishing** or **Safe**, combines learned word counts with offline URL and keyword indicators, and presents measured evaluation results in an interactive Streamlit dashboard.

[![Python tests](https://github.com/yatharth10-coder/Phishing-Email-Detection-Model/actions/workflows/tests.yml/badge.svg)](https://github.com/yatharth10-coder/Phishing-Email-Detection-Model/actions/workflows/tests.yml)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-36C7A3?logo=streamlit)](https://phishing-email-detection-model.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![ML](https://img.shields.io/badge/Model-Multinomial%20Naive%20Bayes-FF9B55)
![Accuracy](https://img.shields.io/badge/Held--out%20accuracy-90.18%25-36C7A3)

**[Launch live dashboard](https://phishing-email-detection-model.streamlit.app/)** · [Source code](https://github.com/yatharth10-coder/Phishing-Email-Detection-Model)

**Educational security assessment:** the application does not open links or perform reputation lookups. Classifications are predictions, not a guarantee that an email is safe. Use fictional or redacted text in the public demo; it processes submitted content on the hosted Python server.

## Dashboard

![Email analysis dashboard with a fictional phishing example](screenshots/dashboard.png)

![Held-out evaluation dashboard](screenshots/model-evaluation.png)

These screenshots are from the actual locally tested application. The same app.py and theme run locally and on Streamlit Community Cloud.

## Project features

- **Real labeled corpus:** trains on 16,287 prepared records derived from the public 18,650-row Phishing Email Detection dataset.
- **Text analysis:** pandas data preparation and Scikit-learn CountVectorizer with a fixed generic vocabulary.
- **Offline URL and keyword analysis:** counts URLs and selected structural indicators (plain HTTP, IP hosts, userinfo, long URLs, punycode and multi-label hosts), alongside urgency, credential, financial and action-word counts.
- **Multinomial Naive Bayes:** learns the relationship between non-negative feature counts and source labels; no hand-written verdicts.
- **Evaluation:** reproducible grouped 80/20 holdout, accuracy, balanced accuracy, class precision, recall, F1 and confusion matrix.
- **Interactive dashboard:** fictional samples, email analyzer, model scores, evidence table, dataset methodology, and downloadable JSON reports.
- **Local CLI:** train and evaluate without a browser, optionally classify a redacted UTF-8 text file.
- **Automated testing:** Python unit and integration tests and a GitHub Actions workflow.

## Measured results

The results below were measured from the shipped prepared corpus with random seed 42, not hard-coded predictions or fabricated scores.

| Measure | Result |
| --- | ---: |
| Source records | 18,650 |
| Prepared records | 16,287 |
| Safe / phishing prepared records | 10,380 / 5,907 |
| Training rows | 13,040 |
| Held-out test rows | 3,247 |
| Held-out accuracy | **90.18%** |
| Balanced accuracy | 89.37% |
| Majority-class baseline accuracy | 63.69% |
| Phishing precision | 86.50% |
| Phishing recall | 86.43% |
| Phishing F1 | 86.47% |

### Confusion matrix

Rows are actual source labels; columns are predicted labels.

| Actual / Predicted | Safe | Phishing |
| --- | ---: | ---: |
| Safe | 1,909 | 159 |
| Phishing | 160 | 1,019 |

The test set includes 160 false negatives. A Safe verdict is not a security guarantee, and these results are not validated on a future or unrelated external corpus.

## Model architecture

```text
Public labeled corpus                     Fictional/redacted input
         |                                          |
         +------ privacy-minimized feature extraction
                             |
         generic word counts + offline URL/keyword indicators
                             |
                 CountVectorizer + ColumnTransformer
                             |
                     Multinomial Naive Bayes
                             |
                 Safe / Phishing + model scores
                             |
                 Signal evidence and JSON report

Training evaluation: grouped stratified 80/20 holdout
                    accuracy / precision / recall / F1 / confusion matrix
```

The generic vocabulary is selected independently of class labels. The CountVectorizer is fitted only on training rows; the held-out test rows are transformed by the fitted pipeline. URL destinations are not fetched. Scores are uncalibrated Naive Bayes scores, not calibrated probabilities of real-world harm.

## Dataset provenance and privacy

Source: **Phishing Email Detection**, by Cyber Cop (subhajournal), from [Kaggle](https://www.kaggle.com/datasets/subhajournal/phishingemails), via [zefang-liu's Hugging Face mirror](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset).

The original file contains 18,650 labeled records. The mirror declares an LGPL-3.0 dataset license. Its downloaded file was verified against its published SHA-256. The raw email corpus is intentionally **not** bundled. The repository includes a derived feature dataset which retains sorted counts of a fixed generic vocabulary and capped numerical indicators rather than original messages, addresses or active links. This is a privacy-minimizing transformation, not a formal anonymization guarantee. The upstream attribution and license texts are included in the data directory.

### Preparation steps

1. Map source labels: Safe Email → 0 and Phishing Email → 1.
2. Exclude missing/blank texts and texts exceeding 20,000 characters.
3. Compute bounded offline URL/keyword indicators; replace explicit URLs and email addresses before text extraction.
4. Retain only allowlisted generic tokens, sort the bag of words and cap per-token and numerical counts at 10.
5. Exclude records with no generic vocabulary. Group by a hash of each message's generic token-presence set, so identical token-presence groups cannot cross the training/test split. Exclude groups with conflicting labels and remove identical prepared records.
6. Split groups into stratified training and test partitions with a fixed random state.

| Exclusion | Rows |
| --- | ---: |
| Missing/blank | 19 |
| Over size limit | 92 |
| No generic vocabulary | 585 |
| Conflicting-label groups | 54 |
| Duplicate feature rows | 1,613 |
| Final prepared records | 16,287 |

The split is approximately 80/20 by group (12,769 train groups, 3,193 test groups). Some campaigns may still have similar emails in different groups; filtering and source label quality may affect results. No external validation, temporal testing or model calibration was performed. Hashes, exact exclusion counts and class counts are recorded in data/dataset_metadata.json.

To independently reproduce the derived dataset, retrieve the source CSV separately from the documented dataset card and run:

```bash
python prepare_dataset.py /path/to/Phishing_Email.csv
```

See [dataset attribution](data/ATTRIBUTION.md) for details and license texts. Ordinary model training needs only the bundled prepared dataset; no dataset download or API key is needed.

## Quick start

Recommended: **Python 3.11 or 3.12**.

### Windows

1. Install Python 3.12 if it is not already installed. For Windows Python Install Manager, open Command Prompt and run `py install 3.12`. The existing Python 3.14 installation can remain.
2. Extract the ZIP.
3. Double-click start-windows.bat. It explicitly selects Python 3.12, creates a project-specific virtual environment in Local AppData, installs compatible binary wheels, and starts Streamlit.
4. Open the local browser URL, select an example and click **Analyze email**. Inspect the Model evaluation tab.
5. Press Ctrl+C in the terminal to stop the app.

The Windows launcher intentionally avoids selecting the newest system Python automatically, because the pinned pandas 2.2.3 package may not provide compatible Windows wheels for Python 3.14. No Visual Studio build tools are needed when the binary wheels are available. The environment is stored outside the repository; do not upload dependency environments to GitHub.

### Terminal (Windows / macOS / Linux)

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

### CLI

```bash
python cli.py
python cli.py --email-file example.txt --output assessment.json
```

The optional email file should contain fictional or redacted UTF-8 text; the optional output file must not already exist. The CLI processes the message locally. Reports do not include raw message text; email analysis reports can include defanged host observations.

## Deploy to Streamlit Community Cloud

Create a GitHub repository named Phishing-Email-Detection-Model and upload the contents of the extracted project folder (including the data directory and hidden configuration files).

At [Streamlit Community Cloud](https://share.streamlit.io/), create an app from that repo:

- Branch: main
- Main file: app.py
- Python version: 3.12

Deploy and test both example inputs and JSON downloads. The deployed application is available at [Phishing Email Detection Model](https://phishing-email-detection-model.streamlit.app/).

## Automated tests

```bash
python -m unittest discover -s tests -v
```

The project was tested with 31 automated tests, including offline URL extraction and masking, corpus integrity, group separation, reproducible evaluation and known demonstration examples. The local dashboard was also tested in a Chromium browser: both classification examples, confusion matrix, analysis/evaluation/metadata downloads.

## Repository structure

```text
Phishing-Email-Detection-Model/
├── app.py
├── cli.py
├── prepare_dataset.py
├── phishing/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   └── model.py
├── data/
│   ├── training_emails.csv
│   ├── dataset_metadata.json
│   ├── ATTRIBUTION.md
│   ├── CORPUS-LGPL-3.0.txt
│   └── CORPUS-GPL-3.0.txt
├── tests/
│   └── test_model.py
├── screenshots/
│   ├── dashboard.png
│   └── model-evaluation.png
├── .streamlit/config.toml
├── .github/workflows/tests.yml
├── .gitignore
├── requirements.txt
├── start-windows.bat
└── README.md
```

## Scope and limitations

- The source corpus may include label noise or other unwanted email categories. No claim is made that every source label was independently verified.
- No DNS, HTTP requests, reputation feeds, attachment execution or active link inspection.
- The model does not validate email authentication headers (SPF, DKIM, DMARC), sender identities or attachments.
- The fixed vocabulary and capped features sacrifice information and may miss novel, multilingual, obfuscated or very short messages.
- Submitted email text in the hosted dashboard is processed on its server and temporarily held in the user session. No raw text is intentionally written to disk by the application. Do not submit sensitive messages.
- This project is a learning tool, not an enterprise email-security product.

## Author

**Yatharth Ganeshe** — BCA, Amity University Mumbai  
[GitHub profile](https://github.com/yatharth10-coder)

## References

- Tutorial: [Asim Code — Phishing Email Detection in Python](https://youtu.be/5qica9DYTGY), supplied transcript; [reference repository](https://github.com/asimcode2050/Asim-Code-Youtube-Channel-Code). This project independently implements the tutorial's vectorization, train/test split, MultinomialNB and evaluation concepts, with expanded features and a genuine sourced dataset.
- [Scikit-learn CountVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html)
- [Scikit-learn MultinomialNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html)
- [Phishing Email Dataset card](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset)
