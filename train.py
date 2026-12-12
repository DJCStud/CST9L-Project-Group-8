"""Train the stacked ensemble and save everything the Streamlit app needs.

Usage:  python train.py --data urlset.csv
Mirrors the notebook (cleaning, grouped 60/20/20 split, RF + NB + TF-IDF/LR -> LR meta-model),
except the Random Forest uses URL-only lexical features so it can score a brand-new URL
(the original 12 columns come from Google Trends / Alexa data that a user cannot supply).
"""
import argparse, json, time
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
from features import lexical_features, registered_domain, logit, LEX_COLS

SEED = 42
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="urlset.csv")
ap.add_argument("--out", default="models")
ap.add_argument("--sample", type=int, default=0, help="optional row cap for quick tests")
a = ap.parse_args()

raw = pd.read_csv(a.data, encoding="latin-1", on_bad_lines="skip", low_memory=False)
df = raw.copy()
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df[df["label"].isin([0, 1])].copy()
df["label"] = df["label"].astype(int)
df = df.dropna(subset=["domain"])
df["domain"] = df["domain"].astype(str).str.strip()
df = df.drop_duplicates(subset="domain").reset_index(drop=True)
if a.sample:
    df = df.sample(min(a.sample, len(df)), random_state=SEED).reset_index(drop=True)
print("Clean rows:", len(df))

X = lexical_features(df["domain"])
y = df["label"].values
host = df["domain"].str.extract(r"^([^/?#]*)")[0].str.lower().fillna("")
g = host.map(registered_domain).values

def group_split(idx, n):
    s = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED)
    tr, te = next(s.split(idx, y[idx], groups=g[idx]))
    return idx[tr], idx[te]

train_idx, test_idx = group_split(np.arange(len(df)), 5)
base_idx, meta_idx = group_split(train_idx, 4)
text = df["domain"]

t = time.time()
rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, max_features="sqrt",
                            class_weight="balanced", n_jobs=-1, random_state=SEED).fit(X.iloc[base_idx], y[base_idx])
tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=5, max_features=200_000,
                        sublinear_tf=True, dtype=np.float32)
lr = LogisticRegression(penalty="l2", C=4, solver="liblinear", class_weight="balanced", random_state=SEED)
lr.fit(tfidf.fit_transform(text.iloc[base_idx]), y[base_idx])
cv = CountVectorizer(token_pattern=r"[a-z0-9]{2,}", lowercase=True, min_df=3, max_features=150_000, binary=True)
nb = MultinomialNB(alpha=0.5).fit(cv.fit_transform(text.iloc[base_idx]), y[base_idx])

def base_probs(idx):
    return {"rf": rf.predict_proba(X.iloc[idx])[:, 1],
            "nb": nb.predict_proba(cv.transform(text.iloc[idx]))[:, 1],
            "tfidf": lr.predict_proba(tfidf.transform(text.iloc[idx]))[:, 1]}

order = ["rf", "nb", "tfidf"]
pm, pt = base_probs(meta_idx), base_probs(test_idx)
meta = LogisticRegression(C=1.0, random_state=SEED).fit(np.column_stack([logit(pm[k]) for k in order]), y[meta_idx])
pt["stack"] = meta.predict_proba(np.column_stack([logit(pt[k]) for k in order]))[:, 1]
print(f"Trained in {time.time()-t:.0f}s")

names = {"rf": "Random Forest", "nb": "Naive Bayes (word tokens)",
         "tfidf": "TF-IDF + Logistic Regression", "stack": "Stacked ensemble (all 3)"}
yt = y[test_idx]; metrics, curves, cms = [], {}, {}
for k, n in names.items():
    p = (pt[k] >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, p).ravel()
    metrics.append({"model": n, "accuracy": accuracy_score(yt, p), "precision": precision_score(yt, p),
                    "recall": recall_score(yt, p), "f1": f1_score(yt, p),
                    "roc_auc": roc_auc_score(yt, pt[k]), "false_pos_rate": fp / (fp + tn)})
    fpr, tpr, _ = roc_curve(yt, pt[k])
    step = max(1, len(fpr) // 300)
    curves[n] = {"fpr": fpr[::step].tolist(), "tpr": tpr[::step].tolist()}
    cms[n] = [[int(tn), int(fp)], [int(fn), int(tp)]]

imp = pd.Series(rf.feature_importances_, index=LEX_COLS).sort_values(ascending=False)
tn_ = np.array(tfidf.get_feature_names_out()); co = lr.coef_[0]
tk = np.array(cv.get_feature_names_out()); d = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
info = {"n_rows": int(len(df)), "n_test": int(len(test_idx)), "metrics": metrics, "curves": curves, "cms": cms,
        "meta_weights": dict(zip(["Random Forest", "Naive Bayes", "TF-IDF + LogReg"], meta.coef_[0].round(3).tolist())),
        "rf_importance": imp.round(4).to_dict(),
        "top_ngrams_phish": tn_[np.argsort(-co)[:15]].tolist(), "top_ngrams_legit": tn_[np.argsort(co)[:15]].tolist(),
        "top_tokens_phish": tk[np.argsort(-d)[:15]].tolist(), "top_tokens_legit": tk[np.argsort(d)[:15]].tolist()}

import os
os.makedirs(a.out, exist_ok=True)
joblib.dump({"rf": rf, "tfidf": tfidf, "lr": lr, "cv": cv, "nb": nb, "meta": meta, "order": order},
            f"{a.out}/ensemble.joblib", compress=3)
json.dump(info, open(f"{a.out}/metrics.json", "w"), indent=1)
print(pd.DataFrame(metrics).round(4).to_string(index=False))
print("Saved to", a.out)
