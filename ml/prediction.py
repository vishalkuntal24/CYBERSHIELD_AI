"""Model loading, URL scoring, and rule-based scam-message analysis."""
import json, os, re, sys
from pathlib import Path
import joblib, pandas as pd
from ml.feature_extraction import extract_features, features_for_model, indicators, FEATURE_NAMES, piracy_hit, is_apk_link, lookalike_brand, parse
from ml import message_prediction

MODEL_DIR = Path(os.environ.get("CYBERSHIELD_MODEL_DIR") or Path(__file__).resolve().parent / "models")
_bundle = None
_source = None   # "real" or "synthetic_baseline"


def _try_load(path):
    try:
        if path.exists():
            b = joblib.load(path)
            if b.get("features") == FEATURE_NAMES: return b
    except Exception:
        pass
    return None


def load_model():
    """Order: (1) model trained on REAL data. (2) only if it does not exist: the legacy SYNTHETIC BASELINE, loudly labelled everywhere
    (API, dashboard, console) so synthetic results can never be mistaken for real-data results."""
    global _bundle, _source
    if _bundle is None:
        b = _try_load(MODEL_DIR / "url_rf.joblib")
        if b: _bundle, _source = b, "real"
        else:
            base = MODEL_DIR / "url_rf_synthetic_baseline.joblib"
            b = _try_load(base)
            if not b:
                print("WARNING: no model trained on real data was found. Building the SYNTHETIC BASELINE (fallback only). "
                      "Run ml/download_datasets.py, ml/prepare_datasets.py urls and ml/train_model.py to replace it.", file=sys.stderr)
                from ml.train_synthetic_baseline import main as train_baseline; train_baseline(); b = _try_load(base)
            _bundle, _source = b, "synthetic_baseline"
    return _bundle


def url_model_info():
    load_model()
    if _source == "real":
        p = MODEL_DIR / "url_metrics.json"
        return {"status": "trained_real", **(json.loads(p.read_text()) if p.exists() else {})}
    p = MODEL_DIR / "url_baseline_metrics.json"
    return {"status": "synthetic_baseline", "warning": "This model was trained on SYNTHETIC data. Its metrics say nothing about real-world accuracy.",
            **(json.loads(p.read_text()) if p.exists() else {})}


def model_metrics():
    i = url_model_info(); t = i.get("test_metrics", {}).get("at_0.5", {})
    return {"data": i.get("data_source") or i.get("data"), "status": i["status"], "accuracy": t.get("accuracy", i.get("accuracy")), "precision": t.get("precision", i.get("precision")),
            "recall": t.get("recall", i.get("recall")), "f1": t.get("f1", i.get("f1")), "test_size": (i.get("dataset") or {}).get("test", i.get("test_size"))}


def label_for(score):
    return "SAFE" if score < 35 else ("SUSPICIOUS" if score < 65 else "MALICIOUS")


def scan_url(url):
    b = load_model()
    mode = b.get("mode", "full")
    fm = features_for_model(url, mode)          # EXACT same function the trainer uses (host-level view for the real model)
    f = extract_features(url)                   # full-URL features: used only for safety floors below
    prob = float(b["model"].predict_proba(pd.DataFrame([fm])[b["features"]])[0][1])
    inds = indicators(url)
    # Blend: ML probability dominates; strong rule indicators nudge the score so explanations match the verdict.
    boost = min(15, sum(i["severity"] for i in inds) * 2)
    score = int(round(min(100, prob * 100 * 0.85 + boost)))
    imp = b["model"].feature_importances_
    top = sorted(((FEATURE_NAMES[i], round(float(imp[i]), 3), round(float(fm[FEATURE_NAMES[i]]), 2)) for i in range(len(imp))), key=lambda x: -x[1])[:5]
    triggered = [i for i in inds if i["triggered"]]
    # Safety floors: some signals are risky regardless of what the model says.
    if f["is_shortener"]: score = max(score, 40)
    if f["typosquat"]: score = max(score, 65)
    elif lookalike_brand(parse(url)[2]): score = max(score, 60)   # fuzzy near-miss of a brand: at least SUSPICIOUS
    if is_apk_link(url): score = max(score, 55)
    if piracy_hit(url): score = max(score, 45)
    summary = ("Flagged because: " + "; ".join(i["name"].lower() for i in triggered)) if triggered else "No common phishing indicators found."
    return {"type": "url", "input": url, "risk_score": score, "label": label_for(score), "ml_probability": round(prob, 4),
            "model": {"source": _source, "representation": mode}, "indicators": inds, "top_model_features": [{"feature": a, "importance": b_, "value": c} for a, b_, c in top],
            "summary": summary, "disclaimer": "Model prediction only, not verified threat intelligence. A SAFE result does not guarantee a site is safe."}


# ---- Scam message detector (rule/pattern based, not ML) ----
CATS = {
    "Urgency / pressure": (18, r"\b(urgent(ly)?|immediately|act now|within \d+ (hours?|minutes?)|last chance|expires? (today|soon)|final notice|asap|right away|don'?t delay)\b",
                           "Scammers create time pressure so you act before thinking."),
    "Fake reward / prize": (22, r"\b(you('ve| have)? won|winner|lottery|prize|congratulations|free (gift|iphone|cash)|claim your (reward|prize|gift)|cashback|jackpot|lucky draw)\b",
                            "Unexpected rewards are a classic bait for fees or personal data."),
    "Financial request": (22, r"\b(transfer|send (money|\$|rs)|processing fee|pay (a )?fee|gift cards?|bitcoin|crypto|wire|western union|advance fee|upi|bank details?)\b",
                          "Requests for money or payment details are high-risk."),
    "Credential / OTP request": (28, r"\b(otp|one[- ]time (password|code)|password|pin\b|cvv|card number|login details?|verify your (account|identity)|aadhaar|ssn|security code|share (the )?code)\b",
                                 "Legitimate organisations never ask you to share OTPs, PINs or passwords."),
    "Impersonation": (16, r"\b(bank|paypal|amazon|microsoft|apple|google|netflix|irs|income tax|customs|courier|fedex|dhl|police|support team|customer care|your account manager|ceo)\b",
                      "Message claims to come from a trusted organisation or authority."),
    "Suspicious app / APK install": (22, r"(\.apk\b|\b(install|download) (the |our |this )?(app|apk)\b|\bmod apk\b|\bcracked (app|apk)\b|\bpremium unlocked\b)",
                                     "Installing apps from links or messages (outside the Play Store) is a common way to deliver malware."),
    "Piracy / illegal download bait": (14, r"\b(free (movie|movies|web ?series) download|hd print|cam ?rip|hdcam|torrent|latest movies free|watch (movies )?free)\b",
                                       "Pirated-content offers are a common bait for malware, ads and scams."),
    "Threat / consequence": (18, r"\b(suspended|blocked|locked|deactivated|legal action|arrest|penalty|fine|terminated|unauthori[sz]ed (login|activity|transaction))\b",
                             "Threats of account loss or legal trouble are used to scare victims."),
}
SHORT = r"https?://\S+|\b(?:bit\.ly|tinyurl\.com|t\.co|cutt\.ly|rb\.gy)/\S+"


def _rule_scan(text):
    findings, spans, score = [], [], 0
    for cat, (w, rx, why) in CATS.items():
        ms = list(re.finditer(rx, text, re.I))
        if ms:
            score += w + min(8, 3 * (len(ms) - 1))
            findings.append({"category": cat, "explanation": why, "matches": sorted({m.group(0).lower() for m in ms})[:6]})
            spans += [{"start": m.start(), "end": m.end(), "category": cat} for m in ms]
    links = []
    for m in re.finditer(SHORT, text, re.I):
        link = m.group(0).rstrip(".,);")
        r = scan_url(link)
        links.append({"url": link, "risk_score": r["risk_score"], "label": r["label"]})
        spans.append({"start": m.start(), "end": m.start() + len(link), "category": "Link"})
        if r["risk_score"] >= 35:
            score += 15 if r["label"] == "SUSPICIOUS" else 25
    if links:
        findings.append({"category": "Link", "explanation": "Contains link(s); URLs were analysed locally by the URL model and never opened.", "matches": [l["url"] for l in links][:4]})
    cats = len([f for f in findings if f["category"] != "Link"])
    if cats >= 3: score += 10
    score = min(100, score)
    threats = [f["category"] for f in findings if f["category"] != "Link"]
    summary = ("Possible scam: pattern(s) detected - " + ", ".join(threats).lower() + ".") if threats else "No common scam patterns detected."
    return {"type": "message", "input": text, "risk_score": score, "label": label_for(score), "findings": findings, "links": links,
            "highlights": sorted(spans, key=lambda s: s["start"]), "summary": summary,
            "disclaimer": "Pattern-based heuristic, not verified threat intelligence. Always verify via the organisation's official channel."}


ACTIONS = {"SAFE": "No strong warning signs, but stay alert: never share OTPs, PINs or passwords, and verify unexpected requests through the organisation's official app or number.",
           "SUSPICIOUS": "Do not click links, install apps or reply. Verify the sender through the official website/app or a number you already trust.",
           "MALICIOUS": "Do not click, reply, pay or share any OTP/PIN. Delete the message and block the sender. If money or data was shared, contact your bank immediately and report it (India: call 1930 or visit cybercrime.gov.in)."}


def scan_message(text):
    """Hybrid assessment = (1) trained ML text classifier + (2) rule-based indicators + (3) URL model on every link.
    The ML probability is reported separately from the final heuristic risk score."""
    r = _rule_scan(text)
    ml = message_prediction.predict(text)
    rule_score = r["risk_score"]; url_max = max([l["risk_score"] for l in r["links"]], default=0)
    if ml["available"]:
        p100 = ml["probability"] * 100
        final = max(rule_score, round(0.7 * p100 + 0.3 * rule_score))
        agree = p100 >= 50 and rule_score >= 35
        if agree: final += 10
        formula = "final = max(rule_score, 0.7*ML% + 0.3*rule_score)" + (" + 10 because ML and rules agree" if agree else "")
    else:
        final, formula = rule_score, "ML model not available: final = rule_score (rule-based only)"
    final = min(100, int(final))
    bits = []
    if ml["available"]: bits.append(f"ML model: {ml['prediction']} ({ml['probability']*100:.0f}%)")
    else: bits.append("ML model not trained: rule-based result only")
    if r["findings"]: bits.append("rule indicators: " + ", ".join(f["category"].lower() for f in r["findings"] if f["category"] != "Link"))
    r.update({"risk_score": final, "label": label_for(final), "ml": ml, "rule_score": rule_score, "rule_indicators": r["findings"], "detected_urls": r["links"],
              "score_breakdown": {"ml_probability": ml.get("probability"), "rule_score": rule_score, "max_link_risk": url_max, "formula": formula},
              "recommended_action": ACTIONS[label_for(final)], "summary": "; ".join(b for b in bits if b) + ".",
              "disclaimer": "Hybrid heuristic: a statistical model (trained on public datasets, not verified threat intelligence) plus pattern rules. A low score does not prove a message is safe. Always verify via the organisation's official channel."})
    return r


# ---- QR payload analysis ----
def scan_qr(payload):
    from urllib.parse import urlparse, parse_qs
    p = payload.strip()
    low = p.lower()
    if " " not in p and (re.match(r"^(https?://|www\.)", low) or re.match(r"^[a-z0-9.-]+\.[a-z]{2,}(/|$|\?)", low)):
        r = scan_url(p); kind = "URL"
        r["summary"] = "QR contains a link. " + r["summary"]
    elif low.startswith("upi://"):
        q = parse_qs(urlparse(p).query)
        payee, amt = q.get("pa", ["unknown"])[0], q.get("am", [None])[0]
        inds = [{"name": "UPI payment QR", "triggered": True, "severity": 2, "detail": f"Scanning this will PAY money to '{payee}'" + (f" (amount {amt})" if amt else "") + "."},
                {"name": "Receiving money never needs a scan or PIN", "triggered": True, "severity": 2, "detail": "Scammers send QR codes saying you will 'receive' money. You only enter your UPI PIN to PAY."}]
        r = {"type": "qr", "input": p, "risk_score": 60, "label": "SUSPICIOUS", "ml_probability": None, "indicators": inds, "top_model_features": [],
             "summary": "QR is a UPI payment request. Pay only if you intended to pay this person.",
             "disclaimer": "Heuristic only. Verify the payee through a trusted channel before paying."}
        kind = "UPI payment"
    else:
        r = scan_message(p); kind = "Text"
        r["summary"] = "QR contains text. " + r["summary"]
    r.update({"type": "qr", "decoded": p, "payload_kind": kind})
    return r
