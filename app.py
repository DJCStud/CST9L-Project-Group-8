import json, os
import joblib, numpy as np, pandas as pd
import streamlit as st
from features import clean_url, lexical_features, logit, LEX_COLS

st.set_page_config(page_title="Phishing URL Detector", page_icon="🎣", layout="wide")
MODEL_PATH, METRICS_PATH = "models/ensemble.joblib", "models/metrics.json"


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return json.load(open(METRICS_PATH))


def predict_batch(urls):
    b = load_bundle()
    u = pd.Series([clean_url(x) for x in urls])
    p = {"rf": b["rf"].predict_proba(lexical_features(u))[:, 1],
         "nb": b["nb"].predict_proba(b["cv"].transform(u))[:, 1],
         "tfidf": b["lr"].predict_proba(b["tfidf"].transform(u))[:, 1]}
    z = np.column_stack([logit(p[k]) for k in b["order"]])
    p["stack"] = b["meta"].predict_proba(z)[:, 1]
    return p


def predict(url):
    b = load_bundle()
    u = clean_url(url)
    p = {"rf": b["rf"].predict_proba(lexical_features(pd.Series([u])))[:, 1][0],
         "nb": b["nb"].predict_proba(b["cv"].transform([u]))[:, 1][0],
         "tfidf": b["lr"].predict_proba(b["tfidf"].transform([u]))[:, 1][0]}
    z = np.array([[logit(np.array(p[k])) for k in b["order"]]])
    p["stack"] = b["meta"].predict_proba(z)[:, 1][0]
    return u, p


st.title("🎣 Phishing URL Detection")
st.caption("Stacked ensemble: Random Forest + Multinomial Naive Bayes + TF-IDF/Logistic Regression → "
           "Logistic Regression meta-model · CST 9/L Machine Learning · Group 8")

if not os.path.exists(MODEL_PATH):
    st.error("Model files not found. Run `python train.py --data urlset.csv` first and commit the `models/` folder.")
    st.stop()

tab1, tab4, tab2, tab3 = st.tabs(["🔍 Check a URL", "📁 Check a CSV", "📊 Model performance", "ℹ️ About"])

with tab1:
    url = st.text_input("Paste a URL", placeholder="http://secure-paypal-login.example.com/webscr?cmd=_login")
    if st.button("Analyze", type="primary") and url.strip():
        u, p = predict(url)
        prob = p["stack"]
        c1, c2 = st.columns([1, 2])
        with c1:
            if prob >= 0.5:
                st.error(f"⚠️ Likely PHISHING\n\n{prob:.1%}")
            else:
                st.success(f"✅ Likely LEGITIMATE\n\nphishing score {prob:.1%}")
            st.progress(float(prob))
        with c2:
            st.write("**Score from each model** (probability of phishing)")
            st.bar_chart(pd.DataFrame({"phishing probability": {
                "Random Forest": p["rf"], "Naive Bayes": p["nb"],
                "TF-IDF + LogReg": p["tfidf"], "Stacked ensemble": p["stack"]}}))
        with st.expander("URL features used by the Random Forest"):
            st.dataframe(lexical_features(pd.Series([u])).T.rename(columns={0: "value"}))
        st.caption("Educational model trained on a 2012 dataset. Do not rely on it as your only protection.")

with tab4:
    st.write("Upload a CSV containing a column of URLs. Every row is scored, and you can download the results.")
    up = st.file_uploader("CSV file", type=["csv", "txt"])
    if up is not None:
        try:
            data = pd.read_csv(up, encoding="latin-1", on_bad_lines="skip", low_memory=False)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()
        if data.empty:
            st.warning("The file has no rows.")
            st.stop()
        guess = next((c for c in data.columns if str(c).lower() in ("domain", "url", "urls", "link", "website")), data.columns[0])
        col = st.selectbox("URL column", data.columns, index=list(data.columns).index(guess))
        thr = st.slider("Phishing threshold", 0.05, 0.95, 0.5, 0.05)
        MAX = 100_000
        if len(data) > MAX:
            st.warning(f"Only the first {MAX:,} rows will be scored.")
            data = data.head(MAX)
        if st.button("Scan CSV", type="primary"):
            data = data.dropna(subset=[col]).reset_index(drop=True)
            with st.spinner(f"Scoring {len(data):,} URLs..."):
                p = predict_batch(data[col].astype(str).tolist())
            out = data.copy()
            out["phishing_score"] = p["stack"].round(4)
            out["prediction"] = np.where(p["stack"] >= thr, "phishing", "legitimate")
            n_ph = int((out["prediction"] == "phishing").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("URLs scanned", f"{len(out):,}")
            c2.metric("Flagged phishing", f"{n_ph:,}")
            c3.metric("Share phishing", f"{n_ph/len(out):.1%}")
            if "label" in out.columns:
                lab = pd.to_numeric(out["label"], errors="coerce")
                ok = lab.isin([0, 1])
                if ok.any():
                    pred = (out["prediction"] == "phishing").astype(int)[ok]
                    acc = (pred == lab[ok].astype(int)).mean()
                    st.info(f"This file has a `label` column (0 = legitimate, 1 = phishing). Accuracy on {int(ok.sum()):,} labelled rows: **{acc:.2%}**")
            show = out.sort_values("phishing_score", ascending=False)
            st.dataframe(show.head(1000), use_container_width=True)
            if len(show) > 1000:
                st.caption("Showing the 1,000 highest-scoring rows. The download contains all rows.")
            st.download_button("⬇️ Download results (CSV)", show.to_csv(index=False).encode("utf-8"),
                               "url_predictions.csv", "text/csv")

with tab2:
    m = load_metrics()
    st.write(f"Held-out test set: **{m['n_test']:,}** URLs (split by website, so no site appears in both train and test).")
    mt = pd.DataFrame(m["metrics"]).set_index("model")
    st.dataframe(mt.style.format("{:.4f}").highlight_max(axis=0, color="#cde8cf"), use_container_width=True)
    a, b = st.columns(2)
    with a:
        st.subheader("ROC curves")
        rows = []
        for n, c in m["curves"].items():
            rows += [{"fpr": x, "tpr": y, "model": n} for x, y in zip(c["fpr"], c["tpr"])]
        st.line_chart(pd.DataFrame(rows), x="fpr", y="tpr", color="model")
    with b:
        st.subheader("Meta-model weights")
        st.bar_chart(pd.Series(m["meta_weights"]))
    st.subheader("Confusion matrices")
    cols = st.columns(len(m["cms"]))
    for col, (n, cm) in zip(cols, m["cms"].items()):
        col.write(f"**{n}**")
        col.dataframe(pd.DataFrame(cm, index=["actual legit", "actual phish"], columns=["pred legit", "pred phish"]))
    x, y = st.columns(2)
    with x:
        st.subheader("Random Forest feature importance")
        st.bar_chart(pd.Series(m["rf_importance"]))
    with y:
        st.subheader("What the text models learned")
        st.write("**Char n-grams → phishing:**", ", ".join(f"`{t}`" for t in m["top_ngrams_phish"][:10]))
        st.write("**Char n-grams → legitimate:**", ", ".join(f"`{t}`" for t in m["top_ngrams_legit"][:10]))
        st.write("**Word tokens → phishing:**", ", ".join(f"`{t}`" for t in m["top_tokens_phish"][:10]))
        st.write("**Word tokens → legitimate:**", ", ".join(f"`{t}`" for t in m["top_tokens_legit"][:10]))

with tab3:
    st.markdown("""
**Dataset:** PhishStorm `urlset.csv` (~96k URLs; phishing from PhishTank 2012, legitimate from DMOZ).
**Task:** supervised binary classification (0 = legitimate, 1 = phishing).

**Deployed ensemble**
| Model | Input |
|---|---|
| Random Forest | 14 URL-only lexical features (length, dots, digits, keywords, entropy…) |
| Multinomial Naive Bayes | URL word tokens |
| TF-IDF (char 2–5-grams) + Logistic Regression | raw URL string |
| Meta-model: Logistic Regression | log-odds of the three scores |

**Note:** the notebook's Random Forest also used the dataset's 12 precomputed columns (Alexa rank, search-engine
overlap, …). Those cannot be computed for a new URL, so the deployed forest uses URL-only features. Its
metrics here come from `train.py` and may differ slightly from the report.

**Limitations:** dataset from 2012, class-balanced, and the two classes come from different sources, so real-world
accuracy will be lower than the test scores.

Authors: Caguioa, Daniel Joseph · Enoc, Khiana Marie
""")
