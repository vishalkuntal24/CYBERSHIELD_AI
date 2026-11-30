"""Inference for the trained message classifier (HAM vs SPAM/PHISHING). Uses the SAME preprocess() as training."""
import json, os
from pathlib import Path
import joblib, numpy as np
from ml.text_preprocess import preprocess, VERSION

MODEL_DIR = Path(os.environ.get("CYBERSHIELD_MODEL_DIR") or Path(__file__).resolve().parent / "models")
_state = {"loaded": False, "clf": None, "vec": None, "meta": None, "weights": None, "problem": None}


def reset(): _state.update(loaded=False, clf=None, vec=None, meta=None, weights=None, problem=None)


def _load():
    if _state["loaded"]: return
    _state["loaded"] = True
    try:
        mp, cp, vp = MODEL_DIR / "message_metrics.json", MODEL_DIR / "message_clf.joblib", MODEL_DIR / "message_vectorizer.joblib"
        if not (mp.exists() and cp.exists() and vp.exists()): _state["problem"] = "not_trained"; return
        meta = json.loads(mp.read_text())
        if meta.get("preprocess_version") != VERSION: _state["problem"] = "preprocessing version mismatch: retrain with ml/train_message_model.py"; return
        clf, vec = joblib.load(cp), joblib.load(vp)
        if hasattr(clf, "coef_"): w = clf.coef_[0]
        else: w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]   # Naive Bayes: log-odds contribution of each term
        _state.update(clf=clf, vec=vec, meta=meta, weights=np.asarray(w))
    except Exception as e:   # corrupted / incompatible files must never crash the app
        _state["problem"] = f"could not load model: {type(e).__name__}"


def available():
    _load(); return _state["clf"] is not None


def info():
    _load()
    if not available(): return {"status": "not_trained", "problem": _state["problem"], "hint": "Run: python ml/download_datasets.py; python ml/prepare_datasets.py messages; python ml/train_message_model.py"}
    return {"status": "trained_real", **json.loads((MODEL_DIR / "message_metrics.json").read_text())}


def predict(text):
    _load()
    if not available(): return {"available": False, "reason": _state["problem"] or "not_trained"}
    X = _state["vec"].transform([preprocess(text)])
    p = float(_state["clf"].predict_proba(X)[0, 1]); thr = float(_state["meta"].get("decision_threshold", 0.5))
    coo, terms = X.tocoo(), []
    names = _state["vec"].get_feature_names_out()
    contrib = sorted(((float(_state["weights"][j] * v), names[j]) for j, v in zip(coo.col, coo.data)), reverse=True)
    terms = [{"term": t, "weight": round(c, 3)} for c, t in contrib[:5] if c > 0]
    return {"available": True, "prediction": "SPAM" if p >= thr else "HAM", "probability": round(p, 4), "threshold": round(thr, 3),
            "algorithm": _state["meta"]["algorithm"], "trained_on": _state["meta"]["dataset"], "data_source": _state["meta"]["data_source"],
            "top_terms": terms, "note": "Probability from a statistical text classifier. 'Top terms' are the model's own weights for words in this message (not a causal explanation)."}
