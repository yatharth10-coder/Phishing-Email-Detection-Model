"""CountVectorizer + lexical URL/keyword features + Multinomial Naive Bayes."""
from dataclasses import dataclass
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, balanced_accuracy_score
from .data import load_dataset, split_dataset, LABEL_NAMES, DATASET_PATH
from .features import bounded_text, feature_record, FEATURE_NAMES, signals, url_observations

def create_pipeline():
    return Pipeline([
        ("features", ColumnTransformer([
            ("text", CountVectorizer(), "text"),
            ("signals", "passthrough", list(FEATURE_NAMES)),
        ])),
        ("classifier", MultinomialNB(alpha=1.0)),
    ])

@dataclass(frozen=True)
class Evaluation:
    dataset_size: int
    train_size: int
    test_size: int
    train_groups: int
    test_groups: int
    class_counts: dict
    accuracy: float
    balanced_accuracy: float
    baseline_accuracy: float
    matrix: list
    classification: dict
    test_predictions: list
    seed: int
    def as_dict(self):
        return self.__dict__.copy()

def train_and_evaluate(path=DATASET_PATH, seed=42):
    frame = load_dataset(path)
    train,test = split_dataset(frame, seed=seed)
    pipeline = create_pipeline()
    pipeline.fit(train, train.label.to_numpy())
    predictions = pipeline.predict(test)
    matrix = confusion_matrix(test.label, predictions, labels=[0,1]).tolist()
    classification = classification_report(test.label, predictions, labels=[0,1],
                                           target_names=["Safe","Phishing"], output_dict=True, zero_division=0)
    majority = int(train.label.mode().iloc[0])
    evaluation = Evaluation(len(frame),len(train),len(test),train.group.nunique(),test.group.nunique(),
        {LABEL_NAMES[i]: int((frame.label==i).sum()) for i in [0,1]},
        float(accuracy_score(test.label,predictions)),float(balanced_accuracy_score(test.label,predictions)),
        float((test.label == majority).mean()), matrix, classification,
        [{"group": str(g), "actual": LABEL_NAMES[int(a)], "predicted": LABEL_NAMES[int(p)]}
            for g,a,p in zip(test.group,test.label,predictions)],seed)
    return pipeline,evaluation

def classify(model, text):
    text = bounded_text(text).strip()
    if not text:
        raise ValueError("Enter a fictional or redacted email first.")
    # Very short inputs are still classified but carry a caution; scores are not calibrated.
    sample = pd.DataFrame([feature_record(text)])
    p = model.predict_proba(sample)[0]
    classes = model.named_steps["classifier"].classes_
    class_scores = {LABEL_NAMES[int(c)]: float(v) for c,v in zip(classes,p)}
    prediction = int(model.predict(sample)[0])
    return {"label": LABEL_NAMES[prediction],"scores": class_scores,"signals":signals(text),
            "urls":url_observations(text),"text_length":len(text),
            "short_input":len(text.split()) < 8 or not sample.iloc[0]["text"],
            "limitations":"Uncalibrated model scores; Safe is not a safety guarantee. URL features are offline structural observations only."}
