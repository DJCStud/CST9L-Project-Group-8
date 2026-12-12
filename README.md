# Phishing URL Detector (Streamlit)

1. `pip install -r requirements.txt`
2. Put `urlset.csv` here, then `python train.py --data urlset.csv` (creates `models/`)
3. `streamlit run app.py`

Deploy: push this folder (including `models/`) to GitHub, then create the app at share.streamlit.io with `app.py` as the entry point.
Keep `models/ensemble.joblib` under GitHub's 100 MB limit (use Git LFS otherwise).
