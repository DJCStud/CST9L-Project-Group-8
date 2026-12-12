import math, re
from collections import Counter
import numpy as np
import pandas as pd

KEYWORDS = ["login", "signin", "verify", "secure", "account", "update", "bank", "paypal",
            "confirm", "password", "webscr", "ebay", "free", "bonus", "lucky"]
LEX_COLS = ["url_len", "host_len", "path_len", "n_dots", "n_hyphens", "n_digits", "digit_ratio",
            "n_slashes", "n_special", "n_subdomains", "has_ip_host", "has_at", "n_keywords", "entropy"]


def clean_url(s: str) -> str:
    """Dataset convention: URL without the http(s):// scheme."""
    s = str(s).strip()
    return re.sub(r"^[a-zA-Z]+://", "", s)


def shannon_entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in Counter(s).values())


def registered_domain(h):
    h = h.split(":")[0]
    if re.fullmatch(r"[\d.]+", h):
        return h
    return ".".join(h.split(".")[-2:])


def lexical_features(urls: pd.Series) -> pd.DataFrame:
    u = urls.astype(str).reset_index(drop=True)
    host = u.str.extract(r"^([^/?#]*)")[0].str.lower().fillna("")
    ul = u.str.lower()
    f = pd.DataFrame(index=u.index)
    f["url_len"] = u.str.len()
    f["host_len"] = host.str.len()
    f["path_len"] = f["url_len"] - f["host_len"]
    f["n_dots"] = u.str.count(r"\.")
    f["n_hyphens"] = u.str.count("-")
    f["n_digits"] = u.str.count(r"\d")
    f["digit_ratio"] = f["n_digits"] / f["url_len"].replace(0, 1)
    f["n_slashes"] = u.str.count("/")
    f["n_special"] = u.str.count(r"[@?=&%_~]")
    f["n_subdomains"] = (host.str.count(r"\.") - 1).clip(lower=0)
    f["has_ip_host"] = host.str.match(r"^\d{1,3}(\.\d{1,3}){3}(:\d+)?$").astype(int)
    f["has_at"] = u.str.contains("@", regex=False).astype(int)
    f["n_keywords"] = sum(ul.str.contains(k, regex=False).astype(int) for k in KEYWORDS)
    f["entropy"] = u.map(shannon_entropy)
    return f[LEX_COLS]


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))
