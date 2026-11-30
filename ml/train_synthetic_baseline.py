"""LEGACY / FALLBACK ONLY. Train a BASELINE phishing-URL classifier on SYNTHETIC data (no public dataset was available offline).
Held-out test split is used for evaluation. Synthetic data is easier than real traffic, so metrics here
are NOT evidence of real-world accuracy. Replace data/ with a real dataset (e.g. PhishTank + Tranco) to retrain."""
import json, os, random, string, sys
from pathlib import Path
import joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.feature_extraction import extract_features, FEATURE_NAMES, BRANDS, SUSP_WORDS, SUSP_TLDS, SHORTENERS

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("CYBERSHIELD_MODEL_DIR") or ROOT / "ml" / "models")
R = random.Random(42)
WORDS = "news shop travel cloud garden music photo code health learn books food sport game movie tech mail city art design science school store media bank pay data research kitchen fitness events jobs maps weather".split()
GOOD_TLD = ["com", "org", "net", "edu", "in", "io", "co.uk", "gov", "info"]
PATHS = ["", "/", "/about", "/products/item-{n}", "/blog/{w}-{w2}", "/docs/{w}", "/search?q={w}", "/login", "/account/settings", "/help/contact", "/news/2024/{w}"]
rs = lambda n: "".join(R.choice(string.ascii_lowercase + string.digits) for _ in range(n))
fill = lambda t: t.format(n=R.randint(1, 9999), w=R.choice(WORDS), w2=R.choice(WORDS))


FREE = ["pages.dev", "web.app", "github.io", "vercel.app", "netlify.app", "blogspot.com", "weebly.com", "glitch.me"]
LEETMAP = {"o": "0", "l": "1", "i": "1", "e": "3", "s": "5"}
rsm = lambda n: "".join(R.choice(string.ascii_letters + string.digits) for _ in range(n))   # mixed case token


def mutate(b):
    t = R.random()
    if t < .5:
        idx = [i for i, ch in enumerate(b) if ch in LEETMAP]
        if idx:
            i = R.choice(idx); return b[:i] + LEETMAP[b[i]] + b[i + 1:]
    if t < .7 and "m" in b: return b.replace("m", "rn", 1)
    i = R.randrange(1, len(b)); return b[:i] + b[i] + b[i:]   # doubled letter


def legit():
    r = R.random()
    if r < .05:   # legitimate short / redirect links
        return "https://" + R.choice(sorted(SHORTENERS)) + "/" + rsm(R.choice([7, 10, 16]))
    if r < .11:   # legitimate free-hosted personal sites
        return "https://" + R.choice(WORDS) + R.choice(WORDS) + "." + R.choice(FREE) + fill(R.choice(PATHS))
    d = R.choice(WORDS) + (R.choice(WORDS) if R.random() < .4 else "")
    if R.random() < .12: d = R.choice(list(BRANDS))
    host = d + "." + R.choice(GOOD_TLD)
    if R.random() < .45: host = R.choice(["www", "blog", "docs", "mail", "shop", "m"]) + "." + host
    if R.random() < .06: host = d + "-" + R.choice(WORDS) + "." + R.choice(GOOD_TLD)
    return ("https" if R.random() < .88 else "http") + "://" + host + fill(R.choice(PATHS))


def phish():
    t = R.random(); b = R.choice(list(BRANDS)); kw = R.choice(SUSP_WORDS); kw2 = R.choice(SUSP_WORDS)
    tld = R.choice(list(SUSP_TLDS) + ["com", "net", "info"])
    if t < .12: u = f"http://{R.randint(11,223)}.{R.randint(0,255)}.{R.randint(0,255)}.{R.randint(1,254)}/{kw}/{rs(6)}.php"
    elif t < .32: u = f"http://{b}.{kw}-{kw2}.{rs(R.randint(4,9))}.{tld}/{kw}"
    elif t < .46: u = f"https://{b}-{kw}-{rs(4)}.{tld}/{kw2}?id={rs(10)}&session={rs(16)}"
    elif t < .54: u = f"http://{rs(R.randint(10,18))}.{tld}/{kw}/{kw2}.html"
    elif t < .62: u = f"https://{b}.com@{rs(8)}.{tld}/{kw}"
    elif t < .72: u = f"https://{R.choice(sorted(SHORTENERS))}/{rsm(R.choice([7, 10, 16]))}"
    elif t < .77: u = f"https://xn--{b}-{rs(5)}.{tld}/{kw}"
    elif t < .86: u = f"https://{b}-{kw}.{R.choice(FREE)}/{R.choice(['', kw2, rs(6)])}"
    elif t < .95: u = f"https://{mutate(b)}.{R.choice(['com','net','in','xyz'])}/{R.choice([kw, '', kw2 + '/' + rs(5)])}"
    else: u = f"https://{R.choice(WORDS)}{R.choice(WORDS)}.{tld}/{kw}"   # hard case, looks plain
    return u


def build(n=6000):
    rows = [(legit(), 0) for _ in range(n // 2)] + [(phish(), 1) for _ in range(n // 2)]
    rows = [(u, y if R.random() > .02 else 1 - y) for u, y in rows]   # 2% label noise
    return pd.DataFrame(rows, columns=["url", "label"])


def main():
    df = build()
    
    X = pd.DataFrame([extract_features(u) for u in df.url])[FEATURE_NAMES]
    Xtr, Xte, ytr, yte = train_test_split(X, df.label, test_size=.25, stratify=df.label, random_state=42)
    clf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    p, r, f, _ = precision_recall_fscore_support(yte, pred, average="binary")
    m = {"data": "SYNTHETIC BASELINE (not real data)", "train_size": len(Xtr), "test_size": len(Xte),
         "accuracy": round(accuracy_score(yte, pred), 4), "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
         "confusion_matrix": confusion_matrix(yte, pred).tolist(),
         "feature_importance": dict(sorted(zip(FEATURE_NAMES, map(lambda v: round(float(v), 4), clf.feature_importances_)), key=lambda x: -x[1]))}
    (MODEL_DIR).mkdir(exist_ok=True)
    joblib.dump({"model": clf, "features": FEATURE_NAMES}, MODEL_DIR / "url_rf_synthetic_baseline.joblib")
    (MODEL_DIR / "url_baseline_metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps({k: v for k, v in m.items() if k != "feature_importance"}, indent=2))


if __name__ == "__main__":
    main()
