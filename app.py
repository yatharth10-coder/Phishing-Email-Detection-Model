"""Streamlit dashboard: email classification, model evaluation, and offline URL signals."""
import json
import pandas as pd
import streamlit as st
from phishing.features import MAX_EMAIL_CHARS
from phishing.model import train_and_evaluate, classify
from phishing.data import DATASET_PATH

st.set_page_config(page_title="Phishing Email Detection Model", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1440px;padding-top:3.3rem;padding-bottom:2rem}
h1 {letter-spacing:-.042em}
h2,h3 {letter-spacing:-.018em}
[data-testid="stMetric"] {background:#111D2B;border:1px solid #293A4C;border-radius:12px;padding:1rem 1.1rem}
[data-testid="stMetricValue"] {font-weight:700}
[data-testid="stForm"] {background:#111D2B;border:1px solid #293A4C;border-radius:12px;padding:1.15rem}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#293A4C}
.stButton button,.stDownloadButton button {border-radius:8px}
[data-testid="stTabs"] button {font-weight:600}
.notice {border-left:3px solid #43CBA6;background:#122820;color:#C0EDE0;border-radius:6px;padding:.78rem 1rem;font-size:.91rem}
.result {background:#0C1622;border:1px solid #2A3B4D;border-radius:13px;padding:1.15rem 1.2rem;margin:.2rem 0}
.result-label {color:#A8BED1;font-size:.85rem;margin-bottom:.35rem}
.result-title {font-size:2rem;font-weight:700;line-height:1.25;letter-spacing:-.03em}
.bar {background:#253447;border-radius:12px;height:9px;overflow:hidden;margin:.4rem 0 .8rem}
.matrix {display:grid;grid-template-columns:1fr 1fr;gap:8px}
.cell {border:1px solid #304357;border-radius:9px;padding:1rem;min-height:88px}
.cell b {font-size:1.65rem;display:block}
.cell span {font-size:.82rem;color:#C4DAE4}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_model():
    return train_and_evaluate()

try:
    with st.spinner("Training and evaluating the Naive Bayes classifier..."):
        model, evaluation = load_model()
    metadata = json.loads(DATASET_PATH.with_name("dataset_metadata.json").read_text(encoding="utf-8"))
except Exception:
    st.error("Model initialization failed. Check that the prepared dataset and dependencies are present.")
    st.stop()

st.caption("EMAIL SECURITY  /  MACHINE LEARNING")
st.title("Phishing Email Detection Model", anchor=False)
st.markdown("Classify email content, inspect suspicious URL and keyword signals, and evaluate the trained Naive Bayes model.")
st.markdown('<div class="notice"><strong>Educational assessment.</strong> Use fictional or redacted text only. Hosted inputs are processed on the Streamlit server; links are never opened. A Safe prediction is not proof of safety.</div>',unsafe_allow_html=True)
a,b,c,d = st.columns(4)
a.metric("Held-out accuracy",f"{evaluation.accuracy:.1%}")
b.metric("Phishing recall",f"{evaluation.classification['Phishing']['recall']:.1%}")
c.metric("Prepared records",f"{evaluation.dataset_size:,}")
d.metric("Test emails",f"{evaluation.test_size:,}")

analyzer, performance, data_tab = st.tabs(["Email analyzer", "Model evaluation", "Dataset & methodology"])
SAFE_SAMPLE = "Subject: Team meeting notes\n\nThe project meeting is scheduled for Thursday. The agenda and research report are ready for the team to review. Please discuss the plan with your manager during the meeting."
PHISH_SAMPLE = "Subject: Account warning\n\n[Training excerpt] Final notice: urgent account verification and password update demanded. The message claims the account expires immediately and references http://training.invalid/review. No genuine recipient or working service."
def format_score(score):
    if score >= 0.99995: return ">99.99%"
    if score < 0.00005: return "<0.01%"
    return f"{score:.2%}"

def set_sample(text):
    st.session_state.email_body = text
    st.session_state.result = None

with analyzer:
    left,right = st.columns([1.12,1],gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("Analyze an email",anchor=False)
            st.caption("Paste the subject and body together. Avoid personal information, passwords or confidential email contents.")
            p,q,r = st.columns(3)
            p.button("Safe sample",on_click=set_sample,args=(SAFE_SAMPLE,),width="stretch")
            q.button("Phishing sample",on_click=set_sample,args=(PHISH_SAMPLE,),width="stretch")
            r.button("Clear",on_click=set_sample,args=("",),width="stretch")
            with st.form("analyze_email",border=False):
                body = st.text_area("Email content",height=235,max_chars=MAX_EMAIL_CHARS,key="email_body",placeholder="Paste a fictional or redacted email here...")
                submit = st.form_submit_button("Analyze email",type="primary",width="stretch")
            if submit:
                try:
                    st.session_state.result = classify(model,body)
                except ValueError as exc:
                    st.session_state.result=None
                    st.warning(str(exc))
    with right:
        with st.container(border=True):
            st.subheader("Classification result",anchor=False)
            result=st.session_state.get("result")
            if result is None:
                st.markdown('<div class="result"><div class="result-label">Model prediction</div><div class="result-title" style="color:#91A6BA">Awaiting analysis</div><p style="color:#B2C5D5;margin:.7rem 0 0">Enter an email or choose an example to generate a classification.</p></div>',unsafe_allow_html=True)
                st.caption("Naive Bayes · learned word counts and offline URL / keyword features")
            else:
                phishing=result["label"]=="Phishing"
                color="#FDBA74" if phishing else "#55D6B1"
                label=result["label"]
                score=result["scores"][label]
                display_score=format_score(score).replace(">","&gt;").replace("<","&lt;")
                st.markdown(f'<div class="result"><div class="result-label">Model prediction</div><div class="result-title" style="color:{color}">{label}</div><div style="display:flex;justify-content:space-between;margin-top:1rem;color:#C8D8E6;font-size:.9rem"><span>Model score (uncalibrated)</span><strong>{display_score}</strong></div><div class="bar"><div style="height:9px;background:{color};width:{score*100:.2f}%"></div></div></div>',unsafe_allow_html=True)
                for name in ("Phishing","Safe"):
                    st.write(f"**{name}** — {format_score(result['scores'][name])}")
                if result["short_input"]:
                    st.warning("Limited recognized text. The model output may be unreliable.")
                if phishing:
                    st.warning("Treat the email as suspicious. Verify the sender independently and avoid following requests or links.")
                else:
                    st.info("The model predicts Safe. Independently verify unexpected requests; false negatives are possible.")
                st.download_button("Download analysis (JSON)",json.dumps(result,indent=2),file_name="email-analysis.json",mime="application/json",width="stretch")
                st.caption("The export excludes the raw email body but includes defanged URL host labels.")
    st.markdown("### Feature evidence")
    result=st.session_state.get("result")
    if result is None:
        st.caption("URL indicators and keyword counts will appear after analysis.")
    else:
        u,k=st.columns([1,1])
        with u:
            with st.container(border=True):
                st.subheader("URL observations",anchor=False)
                st.metric("URLs detected",result["signals"]["URL count"])
                if result["urls"]:
                    st.dataframe(result["urls"],hide_index=True,width="stretch")
                else: st.caption("No HTTP(S) or www URLs detected.")
                st.caption("Structural checks only; no navigation, reputation lookup or DNS.")
        with k:
            with st.container(border=True):
                st.subheader("Email indicators",anchor=False)
                st.dataframe([{"Indicator":name,"Count":count} for name,count in result["signals"].items()],hide_index=True,width="stretch",height=330)
                st.caption("These are observed signals, not causal model explanations or standalone proof of phishing.")

with performance:
    st.markdown("### Held-out evaluation")
    st.caption("Stratified 80/20 token-fingerprint group split · seed 42 · vocabulary fitted on training rows only")
    a,b,c,d=st.columns(4)
    a.metric("Accuracy",f"{evaluation.accuracy:.1%}")
    b.metric("Balanced accuracy",f"{evaluation.balanced_accuracy:.1%}")
    c.metric("Phishing precision",f"{evaluation.classification['Phishing']['precision']:.1%}")
    d.metric("Phishing F1",f"{evaluation.classification['Phishing']['f1-score']:.1%}")
    l,r=st.columns([1,1])
    with l:
        with st.container(border=True):
            st.subheader("Confusion matrix",anchor=False)
            (tn,fp),(fn,tp)=evaluation.matrix
            st.caption("Rows = actual class · Columns = predicted class")
            st.markdown(f'<div class="matrix"><div class="cell" style="background:#143831"><span>Actual Safe → Safe</span><b>{tn:,}</b><span>True negatives</span></div><div class="cell" style="background:#322B24"><span>Actual Safe → Phishing</span><b>{fp:,}</b><span>False positives</span></div><div class="cell" style="background:#41292D"><span>Actual Phishing → Safe</span><b>{fn:,}</b><span>False negatives</span></div><div class="cell" style="background:#143831"><span>Actual Phishing → Phishing</span><b>{tp:,}</b><span>True positives</span></div></div>',unsafe_allow_html=True)
            st.caption("False negatives are potentially dangerous; the model is not a production email filter.")
    with r:
        with st.container(border=True):
            st.subheader("Classification report",anchor=False)
            st.dataframe([{"Class":name,"Precision":f"{evaluation.classification[name]['precision']:.1%}","Recall":f"{evaluation.classification[name]['recall']:.1%}","F1":f"{evaluation.classification[name]['f1-score']:.1%}","Support":int(evaluation.classification[name]['support'])} for name in ("Safe","Phishing","macro avg","weighted avg")],hide_index=True,width="stretch")
            st.caption(f"Majority-class baseline accuracy on the same test set: {evaluation.baseline_accuracy:.1%}.")
    st.download_button("Download evaluation (JSON)",json.dumps(evaluation.as_dict(),indent=2),file_name="model-evaluation.json",mime="application/json")

with data_tab:
    st.markdown("### Training dataset")
    st.write("Public Phishing Email Detection dataset by Cyber Cop, via the zefang-liu Hugging Face mirror. The bundled derived dataset stores only fixed generic word counts and capped offline URL/keyword indicators, not original email bodies.")
    st.markdown("[Dataset card and license](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) · [Original Kaggle dataset](https://www.kaggle.com/datasets/subhajournal/phishingemails)")
    a,b,c=st.columns(3)
    a.metric("Original records",f"{metadata['source_records']:,}")
    b.metric("Training rows",f"{evaluation.train_size:,}")
    c.metric("Test rows",f"{evaluation.test_size:,}")
    st.dataframe([{"Class":label,"Prepared records":count} for label,count in evaluation.class_counts.items()],hide_index=True,width="stretch")
    st.markdown("### Pipeline")
    st.write("Email text → generic token counts + numeric URL and keyword indicators → CountVectorizer / column transformer → Multinomial Naive Bayes → Safe or Phishing.")
    st.write("Duplicate feature rows are removed. Emails with the same generic vocabulary presence share a group, and groups cannot cross train and test. Mixed-label groups are excluded. The holdout is within one source corpus, not an external or temporal validation.")
    st.markdown("### Limitations")
    st.write("Source labels may contain errors, messages from the same campaign may remain in separate groups, and filtering can bias the evaluated subset. Scores are not calibrated probabilities of real-world harm. No attachment analysis, authentication checks, live URL reputation, or production-level guarantees.")
    st.download_button("Download dataset metadata",json.dumps(metadata,indent=2),file_name="dataset-metadata.json",mime="application/json")
st.divider()
st.caption("Python · pandas · scikit-learn · Streamlit  |  Educational model, not a production security control")
