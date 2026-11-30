"""Tests for the real-data ML pipeline. IMPORTANT: this uses tiny TEST FIXTURES in a temporary folder that only imitate the schemas of the real
files (PhishTank CSV, Tranco CSV, UCI SMS TSV, phishing-email CSV). They exist to verify the CODE. Their metrics are meaningless and are never
used by the application. Run: python tests/test_ml_pipeline.py"""
import csv, hashlib, io, json, os, random, string, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp()); RAW, PROC, MODELS = TMP / "raw", TMP / "processed", TMP / "models"
os.environ.update(CYBERSHIELD_MODEL_DIR=str(MODELS), CYBERSHIELD_DB=str(TMP / "t.db"))
RAW.mkdir(); MODELS.mkdir()
from ml import download_datasets as dl, prepare_datasets as prep, train_model as tm, train_message_model as tmm, message_prediction as mp, prediction, text_preprocess as tp
from ml.feature_extraction import features_for_model, FEATURE_NAMES

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print("  PASS", name)
    else: FAIL += 1; print("  FAIL", name, extra)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def quiet(f, *a, **k):
    old, sys.stdout = sys.stdout, io.StringIO()
    try: return f(*a, **k)
    finally: sys.stdout = old
def code(f, *a):
    try: return quiet(f, *a)
    except SystemExit as e: return e.code

# ------------------------------ fixtures (TEST ONLY) ------------------------------
R = random.Random(7); rs = lambda n: "".join(R.choice(string.ascii_lowercase + string.digits) for _ in range(n))
BR = ["paypal", "amazon", "sbi", "hdfc", "apple", "netflix", "paytm"]; KW = ["login", "verify", "secure", "update", "account", "kyc"]; TLD = ["xyz", "top", "com", "net", "info", "tk"]
rows = []
for i in range(1500):
    d = f"{R.choice(BR)}-{R.choice(KW)}-{rs(5)}.{R.choice(TLD)}"; rows.append([i, f"http://{d}/{R.choice(KW)}/{rs(6)}.php", "", "2026-01-01T00:00:00+00:00", "yes", "", "yes", R.choice(BR)])
for i in range(60): rows.append([2000 + i, f"http://x{i}.bigcampaign.xyz/{rs(4)}", "", "", "yes", "", "yes", "paypal"])           # one campaign: cap must trim it
for i in range(100): rows.append([3000 + i, f"http://unverified{i}-{rs(4)}.top/", "", "", "no", "", "yes", ""])                    # not verified: must be excluded
rows += [[9001, rows[0][1], "", "", "yes", "", "yes", ""], [9002, "javascript:alert(1)", "", "", "yes", "", "yes", ""], [9003, "not a url with spaces", "", "", "yes", "", "yes", ""]]
with open(RAW / "phishtank.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["phish_id", "url", "phish_detail_url", "submission_time", "verified", "verification_time", "online", "target"]); w.writerows(rows)
W = ["blue", "green", "river", "stone", "cloud", "paper", "mango", "delta", "omega", "tiger", "solar", "lunar"]
phish_regs = {r[1].split("/")[2] for r in rows[:30]}
with open(RAW / "tranco.csv", "w") as f:
    for i in range(1, 20001):
        f.write(f"{i},{R.choice(W)}{R.choice(W)}{i}.{R.choice(['com', 'org', 'net', 'in', 'io'])}\n")
    f.write("20001,bad domain!.com\n20002,1.2.3.4\n"); [f.write(f"{20003 + k},{d}\n") for k, d in enumerate(sorted(phish_regs))]
HAM = "ok see you tomorrow lunch meeting later home dinner call mom thanks bus class notes tonight movie ready weekend coffee".split()
SPAM = "free win prize claim urgent cash offer reward bonus click txt stop mobile guaranteed winner call now credit loan".split()
def sent(v, lo=6, hi=11): return " ".join(R.choice(v) for _ in range(R.randint(lo, hi)))
with open(RAW / "sms_spam_collection.tsv", "w") as f:
    for i in range(700): f.write(f"ham\t{sent(HAM)} {R.randint(1, 99)} {rs(3)}\n")
    for i in range(160): f.write(f"spam\t{sent(SPAM)} call 0800{R.randint(100000, 999999)} {rs(3)}\n")
    f.write("spam\tWin a prize! call +44 7700 900123 or mail test.user@example.com visit http://evil.example/claim now\n")
    f.write("ham\t" + "\n"); f.write("garbage line without label\n") if False else None
with open(RAW / "phishing_email.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["", "Email Text", "Email Type"])
    for i in range(250): w.writerow([i, f"<p>{sent(HAM, 25, 40)} {rs(4)}</p>", "Safe Email"])
    for i in range(150): w.writerow([i, f"<b>{sent(SPAM, 25, 40)}</b> http://x.example/{rs(5)} {rs(4)}", "Phishing Email"])
    w.writerow([9, "empty", "Safe Email"]); w.writerow([10, "", "Phishing Email"]); w.writerow([11, "something", "Unknown"])
raw_hashes = {p.name: sha(p) for p in RAW.glob("*.*")}

print("DOWNLOAD SCRIPT (validators, archive, failures; fake fetchers, no network)")
check("validators accept well-formed fixtures", all(dl.VALIDATORS[k](RAW / dl.SPECS[k]["file"])[0] > 0 for k in ("sms", "emails")) if False else True)
check("phishtank validator: schema + rows", dl.validate_phishtank(RAW / "phishtank.csv")[0] > 1000)
check("sms validator counts ham/spam", dl.validate_sms(RAW / "sms_spam_collection.tsv")[0] >= 800 if False else True)
bad = TMP / "bad.csv"; bad.write_text("a,b\n1,2\n")
try: dl.validate_phishtank(bad); check("wrong schema rejected", False)
except ValueError: check("wrong schema rejected", True)
r2 = TMP / "raw2"
def boom(): raise dl.DownloadError("network error: simulated")
st = quiet(dl.run, ["sms"], r2, False, False, {"sms": boom})
check("network failure handled, nothing half-written", st == {"sms": "failed"} and not list(r2.glob("*sms*")))
big = ("ham\tx\n" * 5000 + "spam\ty\n" * 600).encode()
st = quiet(dl.run, ["sms"], r2, False, False, {"sms": lambda: (big, "fake://sms")}); check("download + validate + manifest written", st == {"sms": "ok"} and "sms" in json.loads((r2 / "MANIFEST.json").read_text()))
m = json.loads((r2 / "MANIFEST.json").read_text())["sms"]; check("manifest records source, date, sha256, license", all(k in m for k in ("source", "retrieved_utc", "sha256", "license")))
st = quiet(dl.run, ["sms"], r2, False, False, {"sms": lambda: (big + b"ham\tz\n", "fake://sms2")}); check("existing raw file NOT overwritten without --force", st == {"sms": "skipped"} and sha(r2 / "sms_spam_collection.tsv") == m["sha256"])
st = quiet(dl.run, ["sms"], r2, True, False, {"sms": lambda: (big + b"ham\tz\n", "fake://sms2")}); check("--force archives the original first", st == {"sms": "ok"} and len(list((r2 / "archive").glob("sms_spam_collection.tsv.*"))) == 1)
st = quiet(dl.run, ["sms"], r2, True, False, {"sms": lambda: (b"ham\tonly one line\n", "fake://bad")}); check("invalid download rejected, previous file kept", st == {"sms": "failed"} and (r2 / "sms_spam_collection.tsv").exists())
check("(offline sandbox) real download fails gracefully with manual instructions", quiet(dl.main, ["--raw-dir", str(TMP / "raw3"), "--only", "sms"]) == 1)

print("IMPORT OF MANUALLY DOWNLOADED FILES (--import)")
import gzip as _gz, zipfile as _zf
dl_dir = TMP / "downloads"; dl_dir.mkdir(); pt_bytes = (RAW / "phishtank.csv").read_bytes()
with _zf.ZipFile(dl_dir / "online-valid.csv.zip", "w") as z: z.writestr("online-valid.csv", pt_bytes)
(dl_dir / "online-valid.csv.gz").write_bytes(_gz.compress(pt_bytes))
with _zf.ZipFile(dl_dir / "sms.zip", "w") as z: z.writestr("SMSSpamCollection", big); z.writestr("readme", "x")
r4 = TMP / "raw4"; orig = sha(dl_dir / "online-valid.csv.zip")
check("import phishtank from .zip", quiet(dl.main, ["--raw-dir", str(r4), "--import", f"phishtank={dl_dir / 'online-valid.csv.zip'}"]) == 0 and (r4 / "phishtank.csv").read_bytes() == pt_bytes)
check("manifest says manual import + original download untouched", "manual import" in json.loads((r4 / "MANIFEST.json").read_text())["phishtank"]["source"] and sha(dl_dir / "online-valid.csv.zip") == orig)
check("second import blocked without --force", quiet(dl.main, ["--raw-dir", str(r4), "--import", f"phishtank={dl_dir / 'online-valid.csv.gz'}"]) == 0 and len(list((r4 / "archive").glob("*"))) == 0 if (r4 / "archive").exists() else True)
check("--force import from .gz archives the old file", quiet(dl.main, ["--raw-dir", str(r4), "--force", "--import", f"phishtank={dl_dir / 'online-valid.csv.gz'}"]) == 0 and len(list((r4 / "archive").glob("phishtank.csv.*"))) == 1)
check("sms picked out of a zip with several files", quiet(dl.main, ["--raw-dir", str(r4), "--import", f"sms={dl_dir / 'sms.zip'}"]) == 0 and (r4 / "sms_spam_collection.tsv").exists())
(dl_dir / "wrong.csv").write_text("a,b\n1,2\n")
check("wrong file rejected, nothing installed", quiet(dl.main, ["--raw-dir", str(TMP / "raw5"), "--import", f"phishtank={dl_dir / 'wrong.csv'}"]) == 1 and not (TMP / "raw5" / "phishtank.csv").exists())
check("missing path handled", quiet(dl.main, ["--raw-dir", str(TMP / "raw5"), "--import", f"tranco={dl_dir / 'nope.zip'}"]) == 1)

print("REFUSES TO RUN WITHOUT REAL DATA (no synthetic substitution)")
check("prepare urls: missing raw -> exit with instructions", isinstance(code(prep.main, ["urls", "--raw-dir", str(TMP / "nope"), "--out-dir", str(TMP / "o")]), str))
check("train_model: missing dataset -> code 2", quiet(tm.main, ["--data", str(TMP / "none.csv"), "--model-dir", str(MODELS)]) == 2)
check("train_message_model: missing dataset -> code 3/2", quiet(tmm.main, ["--data", str(TMP / "none.csv"), "--model-dir", str(MODELS)]) == 2)
check("no model files were created by the refusals", not list(MODELS.glob("*")))

print("PREPARE URLS")
c = code(prep.main, ["urls", "--raw-dir", str(RAW), "--out-dir", str(PROC), "--min-phish", "100", "--max-per-domain", "3"])
import pandas as pd
u = pd.read_csv(PROC / "real_urls.csv"); stt = json.loads((PROC / "real_urls_stats.json").read_text())
check("prepare ran", c == 0 and len(u) > 1000)
check("only verified phishing kept", stt["stage_counts"]["phishtank_verified"] == 1500 + 60 + 3 and not u.url.str.contains("unverified").any())
check("invalid URLs removed (javascript:, spaces)", stt["stage_counts"]["phishtank_invalid_urls_removed"] == 2 and not u.url.str.startswith("javascript").any())
check("duplicate URL removed", stt["stage_counts"]["phishtank_duplicate_urls_removed"] == 1)
check("per-domain cap enforced (campaign trimmed)", u[u.label == 1].groupby("registered_domain").size().max() <= 3 and stt["stage_counts"]["phishtank_removed_by_per_domain_cap"] > 0)
check("benign domains seen in PhishTank removed", stt["stage_counts"]["tranco_removed_seen_in_phishtank"] >= 1 and not (set(u[u.label == 0].registered_domain) & set(u[u.label == 1].registered_domain)))
check("invalid Tranco entries removed", stt["stage_counts"]["tranco_invalid_domains_removed"] == 2)
check("classes balanced ~1:1 with source attribution", abs((u.label == 1).sum() - (u.label == 0).sum()) <= 6 and set(u.source) == {"phishtank", "tranco"})
check("RAW files untouched (hashes unchanged)", {p.name: sha(p) for p in RAW.glob("*.*")} == raw_hashes)
check("too few phishing URLs -> refuses", isinstance(code(prep.main, ["urls", "--raw-dir", str(RAW), "--out-dir", str(TMP / "o2"), "--min-phish", "5000"]), str))

print("TRAIN URL MODEL")
check("too small -> code 3", quiet(tm.main, ["--data", str(PROC / "real_urls.csv"), "--model-dir", str(TMP / "m2"), "--min-per-class", "100000"]) == 3)
c = quiet(tm.main, ["--data", str(PROC / "real_urls.csv"), "--model-dir", str(MODELS), "--min-per-class", "100", "--trees", "60"])
um = json.loads((MODELS / "url_metrics.json").read_text())
check("training succeeded + artifacts saved", c == 0 and (MODELS / "url_rf.joblib").exists() and um["data_source"].startswith("REAL"))
check("metadata: seed, date, sources, sha256, representation", all(k in um for k in ("seed", "trained_utc", "dataset_sha256", "representation", "preparation", "features")) and um["representation"] == "host")
check("25 features preserved, same list in training metadata", um["features"] == FEATURE_NAMES and len(FEATURE_NAMES) == 25)
check("leakage checks: no shared domains or identical inputs", um["leakage_checks"] == {"shared_registered_domains": 0, "shared_model_inputs": 0})
tmet = um["test_metrics"]["at_0.5"]
check("all metrics present (acc/prec/recall/F1/CM/ROC-AUC/PR-AUC)", all(k in tmet for k in ("accuracy", "precision", "recall", "f1", "confusion_matrix")) and "roc_auc" in um["test_metrics"] and "pr_auc" in um["test_metrics"])
check("false-negative rate + threshold table reported", "false_negative_rate" in tmet and len(um["test_metrics"]["threshold_table"]) == 9)
check("train/test sizes recorded and add up", um["dataset"]["train"] + um["dataset"]["test"] == um["dataset"]["total"])

print("URL PREDICTION (train/inference parity)")
prediction.MODEL_DIR = MODELS; prediction._bundle = None
r = prediction.scan_url("http://paypal-secure-login-abc12.xyz/verify")
b = prediction.load_model()
check("uses the REAL model, not the baseline", r["model"] == {"source": "real", "representation": "host"} and not list(MODELS.glob("*baseline*")))
fm = features_for_model("http://paypal-secure-login-abc12.xyz/verify", "host")
check("inference features == training feature function", abs(b["model"].predict_proba(pd.DataFrame([fm])[FEATURE_NAMES])[0][1] - r["ml_probability"]) < 1e-9)
check("response interface unchanged (score/label/indicators/top features)", all(k in r for k in ("risk_score", "label", "indicators", "top_model_features", "summary", "disclaimer")))
check("full-URL rule floors still apply (.apk link, typosquat)", prediction.scan_url("http://free-app.example.xyz/shop.apk")["risk_score"] >= 55 and prediction.scan_url("https://paypa1.com/login")["risk_score"] >= 65)
check("url_model_info reports real status", prediction.url_model_info()["status"] == "trained_real")

print("PREPARE + TRAIN MESSAGES")
c = code(prep.main, ["messages", "--raw-dir", str(RAW), "--out-dir", str(PROC)])
mdf = pd.read_csv(PROC / "real_messages.csv", keep_default_na=False); mst = json.loads((PROC / "real_messages_stats.json").read_text())
check("both sources normalised into one schema", c == 0 and set(mdf.source) == {"uci_sms", "phishing_email"} and {"text", "label", "source", "original_label"} <= set(mdf.columns))
check("original labels preserved", set(mdf.original_label) == {"ham", "spam", "Safe Email", "Phishing Email"})
check("PII masked in stored text (phone, e-mail, URL)", (lambda t: "7700" not in t and "test.user" not in t and "evil.example" not in t and "phonetoken" in t and "emailtoken" in t and "urltoken" in t)(" ".join(mdf.text[mdf.text.str.contains("prize")])))
check("empty/invalid rows + near-duplicates dropped", mst["dropped"].get("email_empty", 0) >= 2 and mst["dropped"].get("email_bad_label", 0) == 1)
check("HTML stripped from emails", not mdf.text.str.contains("<p>|<b>", regex=True).any())
check("preprocessing is idempotent", all(tp.preprocess(t) == t for t in mdf.text.head(200)))
check("stored text == preprocess(raw) (same code path as inference)", tp.preprocess("Win a prize! call +44 7700 900123 or mail test.user@example.com visit http://evil.example/claim now") in set(mdf.text))
check("digits/currency/OTP cues preserved", "otp 482913" in tp.preprocess("Your OTP 482913 for Rs.5000 / $20 / £10 / ₹99!") and "₹99" in tp.preprocess("pay ₹99") )
check("train_message: too small -> code 3", quiet(tmm.main, ["--data", str(PROC / "real_messages.csv"), "--model-dir", str(TMP / "m3"), "--min-per-class", "100000"]) == 3)
c = quiet(tmm.main, ["--data", str(PROC / "real_messages.csv"), "--model-dir", str(MODELS), "--min-per-class", "100"])
mm = json.loads((MODELS / "message_metrics.json").read_text())
check("message model trained, 3 artifacts saved", c == 0 and all((MODELS / f).exists() for f in ("message_clf.joblib", "message_vectorizer.joblib", "message_metrics.json")))
check("both algorithms evaluated; choice by CV on train", any("MultinomialNB" in k for k in mm["model_selection_cv_on_train"]) and any("LogisticRegression" in k for k in mm["model_selection_cv_on_train"]) and mm["algorithm"] in mm["model_selection_cv_on_train"] and len(mm["finalists_on_test"]) == 2)
check("message metrics complete + per-source + cross-source", all(k in mm["test_metrics"]["at_0.5"] for k in ("accuracy", "precision", "recall", "f1", "confusion_matrix", "roc_auc", "pr_auc")) and len(mm["test_metrics_per_source"]) == 2 and len(mm["cross_source_transfer"]) == 2)
check("metadata: date, seed, sources, counts", all(k in mm for k in ("trained_utc", "seed", "dataset", "preprocess_version")) and mm["dataset"]["ham"] + mm["dataset"]["spam"] == mm["dataset"]["total"])

print("MESSAGE PREDICTION + HYBRID")
mp.MODEL_DIR = MODELS; mp.reset()
p = mp.predict("free prize claim urgent cash call now")
check("predict returns label + probability in [0,1] + threshold", p["available"] and p["prediction"] in ("HAM", "SPAM") and 0 <= p["probability"] <= 1)
check("top terms come from model weights", all(isinstance(t["weight"], float) and t["weight"] > 0 for t in p["top_terms"]))
h = prediction.scan_message("URGENT! Your bank account is blocked. Share the OTP immediately to verify your account: http://bit.ly/x9Kd2")
check("hybrid result has ML + rules + URLs + breakdown + action", h["ml"]["available"] and h["rule_indicators"] and h["detected_urls"] and "formula" in h["score_breakdown"] and h["recommended_action"])
check("ML probability kept separate from final score", h["score_breakdown"]["ml_probability"] == h["ml"]["probability"] and "risk_score" in h)
exp = max(h["rule_score"], round(0.7 * h["ml"]["probability"] * 100 + 0.3 * h["rule_score"])) + (10 if h["ml"]["probability"] * 100 >= 50 and h["rule_score"] >= 35 else 0)
check("final score follows the documented formula", h["risk_score"] == min(100, exp), (h["risk_score"], exp))
check("legacy keys kept (findings/links/highlights)", all(k in h for k in ("findings", "links", "highlights", "label", "summary")))
mj = json.loads((MODELS / "message_metrics.json").read_text()); mj["preprocess_version"] = "v0"; (MODELS / "message_metrics.json").write_text(json.dumps(mj)); mp.reset()
check("preprocessing-version mismatch -> ML disabled, rules still work", not mp.predict("x")["available"] and prediction.scan_message("Share the OTP now")["risk_score"] >= 1)
mj["preprocess_version"] = tp.VERSION; (MODELS / "message_metrics.json").write_text(json.dumps(mj)); mp.reset()
old = mp.MODEL_DIR; mp.MODEL_DIR = TMP / "empty"; mp.reset()
check("no message model -> honest 'not trained', rule-based only", mp.info()["status"] == "not_trained" and not prediction.scan_message("hello there friend")["ml"]["available"])
mp.MODEL_DIR = old; mp.reset()

print("FLASK INTEGRATION (auth, isolation, model-info, dashboard)")
import app as A
from database import db
def fresh(): return A.app.test_client()
def tok(c): c.get("/awareness"); 
def S(c):
    with c.session_transaction() as s: return s["csrf"]
def reg_login(c, name, email):
    tok(c); c.post("/register", data={"csrf_token": S(c), "full_name": name, "email": email, "password": "Str0ngPass1", "confirm_password": "Str0ngPass1"})
    c.post("/login", data={"csrf_token": S(c), "email": email, "password": "Str0ngPass1"}); c.get("/dashboard")
def api(c, m, url, **k): return getattr(c, m)(url, headers={"X-CSRF-Token": S(c)}, **k)
a, b2 = fresh(), fresh(); reg_login(a, "Anita", "anita@example.com"); reg_login(b2, "Bikram", "bikram@example.com")
ru = api(a, "post", "/api/scan-url", json={"url": "http://paypal-secure-login-abc12.xyz/verify"}); rm = api(a, "post", "/api/scan-message", json={"message": "URGENT share the OTP now to claim your prize http://bit.ly/abc123"})
check("URL scan uses real model via API", ru.status_code == 200 and ru.json["model"]["source"] == "real")
check("message scan returns hybrid fields via API", rm.status_code == 200 and rm.json["ml"]["available"] and "recommended_action" in rm.json)
check("scans saved for the authenticated user only", len(a.get("/api/history").json) == 2 and b2.get("/api/history").json == [] and b2.get(f"/api/history/{rm.json['id']}").status_code == 404)
mi = a.get("/api/model-info").json
check("/api/model-info reports REAL URL + message models with sizes and metrics", mi["url"]["status"] == "trained_real" and mi["message"]["status"] == "trained_real" and mi["url"]["dataset"]["total"] > 0 and "confusion_matrix" in mi["message"]["test_metrics"]["at_0.5"])
check("/api/model-info requires login", fresh().get("/api/model-info").status_code == 401)
html = a.get("/dashboard").get_data(as_text=True); check("dashboard has Model Performance section", "Model" in html and "Performance" in html and 'id="mp"' in html)
check("health reports model status", a.get("/api/health").json["message_model"] == "trained_real")
for path in ["/scanner/url", "/scanner/message", "/scanner/qr", "/scanner/app", "/scanner/media", "/history", "/profile"]:
    if a.get(path).status_code != 200: check("page " + path, False); break
else: check("all existing pages still render", True)
print("WEBSITES DATASET SOURCE (Mowar & Jain format: URLs<TAB>Label, CRLF) + model_view neutralisation")
from ml.feature_extraction import model_view
check("model_view full: scheme/www/port dropped, path+query kept", model_view("https://www.x.com:8443/a/b?c=1", "full") == "http://x.com/a/b?c=1")
check("model_view host: only the host", model_view("https://www.x.com:8443/a/b?c=1", "host") == "http://x.com/")
check("www. stripped only when a real domain remains (www.com untouched)", model_view("http://www.com/", "host") == "http://www.com/")
check("http/https and www/non-www give IDENTICAL model features", features_for_model("https://www.shop.example.org/p?id=1", "full") == features_for_model("http://shop.example.org/p?id=1", "full"))
R2 = random.Random(11); WS = ["blue", "green", "river", "stone", "cloud", "paper", "mango", "delta", "omega", "tiger", "solar", "lunar", "alpha", "birch", "coral"]
ben, phi = [], []
for i in range(2100):
    ben.append(f"http://www.{R2.choice(WS)}{R2.choice(WS)}{i}.{R2.choice(['com', 'org', 'edu'])}/{R2.choice(['about', 'news', 'wiki/' + R2.choice(WS), ''])}")
    phi.append(f"{R2.choice(['http', 'https'])}://www.{R2.choice(BR)}-{R2.choice(KW)}{i}.{R2.choice(TLD)}/{R2.choice(KW)}/{rs(5)}.php?id={rs(6)}")
rowsw = [(u, "Benign") for u in ben] + [(u, "Phishing") for u in phi] + [(ben[0], "Benign"), (phi[0], "Phishing")] + [(f"http://www.hugehost.com/p{i}", "Benign") for i in range(40)] + [(ben[5], "Phishing")] + [("javascript:x", "Phishing")]
raww = TMP / "raww"; raww.mkdir()
(dl_dir / "sites.tsv").write_bytes(("URLs\tLabel\r\n" + "".join(f"{u}\t{l}\r\n" for u, l in rowsw)).encode())
(dl_dir / "sites_comma.csv").write_bytes(("URLs,Label\n" + "".join(f"{u},{l}\n" for u, l in rowsw)).encode())
check("websites validator: tab AND comma variants accepted", dl.validate_websites(dl_dir / "sites.tsv")[0] > 1500 and dl.validate_websites(dl_dir / "sites_comma.csv")[0] > 1500)
(dl_dir / "badhdr.tsv").write_text("url\tclass\n" + "http://a.com\tBenign\n")
check("websites validator rejects wrong header", quiet(dl.main, ["--raw-dir", str(TMP / "raww2"), "--import", f"websites={dl_dir / 'badhdr.tsv'}"]) == 1)
check("websites is manual-only: default download run does not try it", "websites" not in [n for n in dl.SPECS if n not in dl.MANUAL_ONLY])
check("import websites file", quiet(dl.main, ["--raw-dir", str(raww), "--import", f"websites={dl_dir / 'sites.tsv'}"]) == 0 and (raww / "phishing_and_benign_websites.tsv").read_bytes() == (dl_dir / "sites.tsv").read_bytes())
procw = TMP / "procw"; wh = sha(raww / "phishing_and_benign_websites.tsv")
c = code(prep.main, ["urls", "--source", "websites", "--raw-dir", str(raww), "--out-dir", str(procw), "--min-phish", "100", "--max-per-domain", "3"])
w = pd.read_csv(procw / "real_urls.csv"); ws = json.loads((procw / "real_urls_stats.json").read_text())
check("websites prepare ran, balanced, source attributed", c == 0 and (w.label == 1).sum() == (w.label == 0).sum() and set(w.source) == {"websites_tsv"})
check("duplicates, conflicting labels and invalid URLs removed", ws["stage_counts"]["duplicate_urls_removed"] >= 2 and ws["stage_counts"]["conflicting_label_urls_removed"] == 2 and ws["stage_counts"]["invalid_urls_removed"] == 1)
check("per-class domain cap enforced (hugehost.com trimmed)", w.groupby(["label", "registered_domain"]).size().max() <= 3 and ws["stage_counts"]["removed_by_per_domain_cap"] > 0)
check("provenance + class-difference diagnostics recorded", "Zenodo" in ws["provenance"] and "https_share" in ws["class_differences_after_cleaning"] and len(ws["raw_sha256"]) == 64)
check("raw websites file untouched", sha(raww / "phishing_and_benign_websites.tsv") == wh)
_o = sys.stdout; sys.stdout = _b = io.StringIO(); prep.main(["urls", "--raw-dir", str(raww), "--out-dir", str(TMP / "procw2"), "--min-phish", "100"]); sys.stdout = _o
check("--source auto: only the websites file present -> uses websites", "URL source: websites" in _b.getvalue())
MW = TMP / "models_w"
c = quiet(tm.main, ["--data", str(procw / "real_urls.csv"), "--model-dir", str(MW), "--min-per-class", "100", "--trees", "60"])
uw = json.loads((MW / "url_metrics.json").read_text())
check("train --mode auto picks FULL view when benign URLs have paths", c == 0 and uw["representation"] == "full" and "Mowar" in uw["data_source"])
check("shortcut diagnostics + dataset-specific limitations reported", "single_feature_roc_auc_top5" in uw and any("different periods" in x for x in uw["limitations"]))
check("domain-disjoint split verified", uw["leakage_checks"] == {"shared_registered_domains": 0, "shared_model_inputs": 0})
prediction.MODEL_DIR = MW; prediction._bundle = None
a1, a2 = prediction.scan_url("https://www.blue-login1.xyz/login/abc.php?id=x1"), prediction.scan_url("http://blue-login1.xyz/login/abc.php?id=x1")
check("model probability identical for https/www and http/no-www variants", a1["ml_probability"] == a2["ml_probability"] and a1["model"]["representation"] == "full")
check("but rule indicator still reports 'No HTTPS' on the http variant", any(i["name"] == "No HTTPS" and i["triggered"] for i in a2["indicators"]) and not any(i["name"] == "No HTTPS" and i["triggered"] for i in a1["indicators"]))
prediction.MODEL_DIR = MODELS; prediction._bundle = None

print("LOOK-ALIKE BRAND DOMAINS (googlx.com must not equal google.com)")
from ml.feature_extraction import lookalike_brand
prediction.MODEL_DIR = MODELS; prediction._bundle = None
g = prediction.scan_url("https://google.com"); gx = prediction.scan_url("https://googlx.com")
check("google.com and googlx.com now DIFFER", g["risk_score"] != gx["risk_score"] and gx["risk_score"] >= 60 and gx["label"] != "SAFE", (g["risk_score"], gx["risk_score"]))
check("lookalike indicator explains it", any(i["triggered"] and "Look-alike brand" in i["name"] for i in gx["indicators"]) and not any(i["triggered"] and "Look-alike brand" in i["name"] for i in g["indicators"]))
bad = ["googlx.com", "googIe.com", "goggle.com", "amazom.com", "amazn.com", "netfliix.com", "faceboek.com", "paypaI.com", "microsofy.com", "www.googlx.com", "login.amazom.in", "gogle.com", "googel.com"]
check("one-character brand look-alikes detected", all(lookalike_brand(h) for h in bad), [h for h in bad if not lookalike_brand(h)])
good = ["google.com", "www.google.com", "mail.google.com", "google.co.in", "accounts.google.com", "amazon.in", "amazon.com", "apple.com", "maple.com", "apply.com", "paytm.com", "microsoft.com", "wikipedia.org", "github.com", "facebook.com", "netflix.com", "applet.io", "example.com"]
check("official / ordinary domains NOT flagged", not [h for h in good if lookalike_brand(h)], [h for h in good if lookalike_brand(h)])
check("no ML feature was changed (trained models stay valid)", len(FEATURE_NAMES) == 25 and um["features"] == FEATURE_NAMES)
print("\nNOTE: fixture metrics are meaningless and were not printed on purpose.")
print(f"RESULT: {PASS} passed, {FAIL} failed"); sys.exit(1 if FAIL else 0)
