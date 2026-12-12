import json, os
import joblib, numpy as np, pandas as pd
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PAL = ["#9aa5b1", "#5b7c99", "#1f3a5f", "#a61e22"]


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_facecolor("#fafaf7"); ax.figure.patch.set_facecolor("#fafaf7")
    ax.tick_params(labelsize=8); ax.grid(axis="y", color="#e7e5dc", lw=.8); ax.set_axisbelow(True)


def hbar(series, color="#1f3a5f"):
    fig, ax = plt.subplots(figsize=(5, max(2, .32 * len(series))))
    series = series.sort_values()
    ax.barh(series.index, series.values, color=color); style(ax); ax.grid(axis="x", color="#e7e5dc"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); return fig


from features import clean_url, lexical_features, logit, LEX_COLS

st.set_page_config(page_title="Phishing URL Detector", layout="wide")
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


st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {max-width: 1100px; padding-top: 2.2rem;}
h1, h2, h3 {letter-spacing: -0.01em; font-weight: 600;}
.hero {border-bottom: 1px solid #d9d7ce; padding-bottom: 1rem; margin-bottom: 1.2rem;}
.hero .eyebrow {font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; color: #6b7280;}
.hero h1 {margin: .15rem 0 .3rem 0; font-size: 2rem;}
.hero p {color: #4b5563; margin: 0; font-size: .95rem;}
.stTabs [data-baseweb="tab-list"] {gap: 1.6rem; border-bottom: 1px solid #d9d7ce;}
.stTabs [data-baseweb="tab"] {padding: .5rem 0; font-weight: 500;}
.verdict {border: 1px solid #d9d7ce; border-left: 6px solid var(--c); border-radius: 6px;
          padding: 1rem 1.2rem; background: #fff;}
.verdict .lbl {font-size: .75rem; letter-spacing: .1em; text-transform: uppercase; color: #6b7280;}
.verdict .res {font-size: 1.5rem; font-weight: 600; color: var(--c); margin: .1rem 0;}
.verdict .sc {color: #4b5563; font-size: .9rem;}
.mrow {display: flex; align-items: center; margin: .5rem 0; font-size: .9rem;}
.mrow .nm {width: 11rem; color: #374151;}
.mrow .tr {flex: 1; height: 10px; background: #e7e5dc; border-radius: 5px; overflow: hidden;}
.mrow .fl {height: 100%; background: #1f3a5f;}
.mrow .vl {width: 4rem; text-align: right; font-variant-numeric: tabular-nums; color: #374151;}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #d9d7ce; border-radius: 6px; padding: .7rem 1rem;}
</style>
<div class="hero">
  <div class="eyebrow">CST 9/L Machine Learning &middot; Group 8</div>
  <h1>Phishing URL Detection</h1>
  <p>A stacked ensemble of a Random Forest, Naive Bayes and TF-IDF Logistic Regression, combined by a meta-model.</p>
</div>
""", unsafe_allow_html=True)

if not os.path.exists(MODEL_PATH):
    st.error("Model files not found. Run `python train.py --data urlset.csv` first and commit the `models/` folder.")
    st.stop()

tab1, tab4, tab2, tab3 = st.tabs(["Check a URL", "Check a CSV", "Model performance", "About"])

with tab1:
    url = st.text_input("Paste a URL", placeholder="http://secure-paypal-login.example.com/webscr?cmd=_login")
    if st.button("Analyze", type="primary") and url.strip():
        u, p = predict(url)
        prob = p["stack"]
        c1, c2 = st.columns([1, 1.6], gap="large")
        with c1:
            bad = prob >= 0.5
            st.markdown(f"""<div class="verdict" style="--c:{'#a61e22' if bad else '#2f6b3f'}">
<div class="lbl">Verdict</div><div class="res">{'Likely phishing' if bad else 'Likely legitimate'}</div>
<div class="sc">Phishing score {prob:.1%}</div></div>""", unsafe_allow_html=True)
        with c2:
            rows = [("Random Forest", p["rf"]), ("Naive Bayes", p["nb"]),
                    ("TF-IDF + Logistic Reg.", p["tfidf"]), ("Stacked ensemble", p["stack"])]
            st.markdown("<div style='font-size:.8rem;color:#6b7280;margin-bottom:.2rem'>Probability of phishing, by model</div>"
                        + "".join(f'<div class="mrow"><span class="nm">{n}</span><span class="tr"><span class="fl" style="display:block;width:{v*100:.1f}%"></span></span><span class="vl">{v:.1%}</span></div>' for n, v in rows),
                        unsafe_allow_html=True)
        with st.expander("URL features used by the Random Forest"):
            st.dataframe(lexical_features(pd.Series([u])).T.rename(columns={0: "value"}))
        st.caption("Educational model trained on a 2012 dataset. Do not rely on it as your only protection.")

with tab4:
    import io
    st.write("Upload a CSV containing a column of URLs. Files are scored in chunks, so large files (hundreds of thousands of rows) work.")
    up = st.file_uploader("CSV file", type=["csv", "txt"])
    if up is not None:
        try:
            head = pd.read_csv(up, encoding="latin-1", on_bad_lines="skip", low_memory=False, nrows=5)
            up.seek(0)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()
        if head.empty:
            st.warning("The file has no rows.")
            st.stop()
        cols = list(head.columns)
        guess = next((c for c in cols if str(c).lower() in ("domain", "url", "urls", "link", "website")), cols[0])
        col = st.selectbox("URL column", cols, index=cols.index(guess))
        thr = st.slider("Phishing threshold", 0.05, 0.95, 0.5, 0.05,
                        help="Score cutoff: URLs scoring at or above it are labelled phishing.")
        if st.button("Scan CSV", type="primary"):
            CHUNK = 50_000
            import tempfile
            tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='', encoding='utf-8')
            top_parts = []
            total = n_ph = lab_ok = lab_hit = 0
            first = True
            bar = st.progress(0.0, text="Scanning...")
            up.seek(0, 2); size = max(up.tell(), 1); up.seek(0)
            reader = pd.read_csv(up, encoding="latin-1", on_bad_lines="skip", low_memory=False,
                                 chunksize=CHUNK, dtype=str)
            for ch in reader:
                ch = ch.dropna(subset=[col]).reset_index(drop=True)
                if ch.empty:
                    continue
                p = predict_batch(ch[col].astype(str).tolist())["stack"]
                ch["phishing_score"] = p.round(4)
                ch["prediction"] = np.where(p >= thr, "phishing", "legitimate")
                total += len(ch); n_ph += int((p >= thr).sum())
                if "label" in ch.columns:
                    lab = pd.to_numeric(ch["label"], errors="coerce"); ok = lab.isin([0, 1])
                    lab_ok += int(ok.sum())
                    lab_hit += int(((p >= thr).astype(int)[ok.values] == lab[ok].astype(int).values).sum())
                ch.to_csv(tmp, index=False, header=first); first = False
                top_parts.append(ch.nlargest(1000, "phishing_score"))
                top_parts = [pd.concat(top_parts).nlargest(1000, "phishing_score")]
                bar.progress(min(up.tell() / size, 1.0), text=f"Scored {total:,} URLs...")
            tmp.close()
            bar.progress(1.0, text=f"Done. Scored {total:,} URLs.")
            if total == 0:
                st.warning("No URLs found in that column.")
                st.stop()
            c1, c2, c3 = st.columns(3)
            c1.metric("URLs scanned", f"{total:,}")
            c2.metric("Flagged phishing", f"{n_ph:,}")
            c3.metric("Share phishing", f"{n_ph/total:.1%}")
            if lab_ok:
                st.info(f"This file has a `label` column (0 = legitimate, 1 = phishing). Accuracy on {lab_ok:,} labelled rows: **{lab_hit/lab_ok:.2%}**")
            st.dataframe(top_parts[0], width="stretch")
            st.caption("Showing the 1,000 highest-scoring rows. The download contains all rows.")
            st.download_button("Download results (CSV)", open(tmp.name, "rb"),
                               "url_predictions.csv", "text/csv")

with tab2:
    m = load_metrics()
    st.write(f"Held-out test set: **{m['n_test']:,}** URLs (split by website, so no site appears in both train and test).")
    mt = pd.DataFrame(m["metrics"]).set_index("model")
    st.dataframe(mt.style.format("{:.4f}").highlight_max(axis=0, color="#dfe8f2", subset=["accuracy", "precision", "recall", "f1", "roc_auc"]).highlight_min(axis=0, color="#dfe8f2", subset=["false_pos_rate"]), width="stretch")
    a, b = st.columns(2)
    with a:
        st.subheader("ROC curves")
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for (n, c), col in zip(m["curves"].items(), PAL):
            ax.plot(c["fpr"], c["tpr"], color=col, lw=2.2 if "Stacked" in n else 1.3, label=n)
        ax.plot([0, 1], [0, 1], ls="--", color="#c7c4b8", lw=.8)
        ax.set_xlabel("False positive rate", fontsize=8); ax.set_ylabel("True positive rate", fontsize=8)
        style(ax); ax.legend(fontsize=7, frameon=False, loc="lower right"); fig.tight_layout(); st.pyplot(fig)
    with b:
        st.subheader("Meta-model weights")
        st.pyplot(hbar(pd.Series(m["meta_weights"])))
    st.subheader("Confusion matrices")
    cols = st.columns(len(m["cms"]))
    for col, (n, cm) in zip(cols, m["cms"].items()):
        col.write(f"**{n}**")
        col.table(pd.DataFrame(cm, index=["Actual legit", "Actual phish"], columns=["Pred legit", "Pred phish"]))
    x, y = st.columns(2)
    with x:
        st.subheader("Random Forest feature importance")
        st.pyplot(hbar(pd.Series(m["rf_importance"]).sort_values(ascending=False).head(10)))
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
