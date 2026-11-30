from flask import Flask, g, jsonify, render_template, request
import auth
from auth import login_required
from database import db
from ml import prediction, qr, apk, media, message_prediction
from werkzeug.utils import secure_filename
import re

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 105 * 1024 * 1024   # videos up to 100 MB; JSON/text fields are limited separately
db.init_db()
auth.init_app(app)
try:
    prediction.load_model(); MODEL_OK = True
except Exception as e:  # pragma: no cover
    MODEL_OK = False; print("Model load failed:", e)


@app.after_request
def headers(r):
    r.headers["X-Content-Type-Options"] = "nosniff"; r.headers["X-Frame-Options"] = "DENY"
    r.headers["Referrer-Policy"] = "no-referrer"
    return r


def err(msg, code=400): return jsonify({"error": msg}), code


def body_text(key, maxlen, minlen=1):
    d = request.get_json(silent=True)
    if not isinstance(d, dict) or not isinstance(d.get(key), str): return None, "JSON body with a string '%s' field is required." % key
    v = d[key].strip()
    if len(v) < minlen: return None, "'%s' must not be empty." % key
    if len(v) > maxlen: return None, "'%s' exceeds %d characters." % (key, maxlen)
    if "\x00" in v: return None, "Invalid characters in input."
    return v, None


@app.post("/api/scan-url")
@login_required
def scan_url():
    url, e = body_text("url", 2048)
    if e: return err(e)
    if any(c.isspace() for c in url) or "." not in url.split("//")[-1].split("/")[0] and not url.split("//")[-1].startswith("["):
        return err("Please enter a valid URL or domain (e.g. example.com/path).")
    r = prediction.scan_url(url)
    r["id"] = db.save_scan(g.user["id"], "url", url, r["risk_score"], r["label"], r)
    return jsonify(r)


@app.post("/api/scan-message")
@login_required
def scan_message():
    t, e = body_text("message", 5000, 5)
    if e: return err(e)
    r = prediction.scan_message(t)
    r["id"] = db.save_scan(g.user["id"], "message", t, r["risk_score"], r["label"], r)
    return jsonify(r)


@app.post("/api/scan-qr")
@login_required
def scan_qr():
    f = request.files.get("image")
    if not f or not f.filename: return err("Upload an image file in the 'image' field.")
    data = f.read()
    if not data: return err("Uploaded file is empty.")
    try: payload = qr.decode_qr(data)
    except ValueError as e: return err(str(e))
    if not payload: return err("No QR code could be found in this image. Try a clearer, closer photo.", 422)
    payload = payload.strip()[:2048]
    r = prediction.scan_qr(payload)
    r["id"] = db.save_scan(g.user["id"], "qr", payload, r["risk_score"], r["label"], r)
    return jsonify(r)


@app.post("/api/scan-app")
@login_required
def scan_app():
    f = request.files.get("apk")
    try:
        if f and f.filename:
            data = f.read()
            if not data: return err("Uploaded file is empty.")
            r = apk.analyze_apk(data, secure_filename(f.filename) or "app.apk")
        else:
            d = request.get_json(silent=True)
            if not isinstance(d, dict): return err("Upload an APK file or send app details as JSON.")
            name, pkg, src, perms = (d.get(k) for k in ("app_name", "package_name", "source", "permissions"))
            if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100: return err("'app_name' (1-100 characters) is required.")
            if pkg is not None and not isinstance(pkg, str): return err("'package_name' must be text.")
            pkg = (pkg or "").strip()
            if pkg and (len(pkg) > 150 or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z0-9_]+)+", pkg)): return err("'package_name' must look like com.example.app.")
            if src not in ("play_store", "third_party", "message_link", "unknown"): return err("'source' must be play_store, third_party, message_link or unknown.")
            if perms is not None and (not isinstance(perms, str) or len(perms) > 3000): return err("'permissions' must be text under 3000 characters.")
            r = apk.analyze_info(name.strip(), pkg, src, perms or "")
    except ValueError as e:
        return err(str(e))
    r["id"] = db.save_scan(g.user["id"], "app", r["input"], r["risk_score"], r["label"], r)
    return jsonify(r)


def read_media_upload():
    f = request.files.get("file")
    if not f or not f.filename: return None, None, "Upload a file in the 'file' field."
    data = f.read()
    if not data: return None, None, "Uploaded file is empty."
    return data, secure_filename(f.filename) or "file", None


@app.post("/api/scan-media")
@login_required
def scan_media():
    data, name, e = read_media_upload()
    if e: return err(e)
    try: a = media.analyze(data, name)
    except ValueError as ex: return err(str(ex))
    r = media.build_result(a, name, db.list_fingerprints(g.user["id"], True))
    r["id"] = db.save_scan(g.user["id"], "media", name, r["risk_score"], r["label"], r)
    return jsonify(r)


@app.post("/api/media/register")
@login_required
def media_register():
    data, name, e = read_media_upload()
    if e: return err(e)
    label = (request.form.get("name") or name).strip()[:100] or name
    try: a = media.analyze(data, name, n_frames=12)
    except ValueError as ex: return err(str(ex))
    fid = db.add_fingerprint(g.user["id"], a["kind"], label, a["sha256"], {"frames": a["frames"]})
    return jsonify({"id": fid, "name": label, "kind": a["kind"]}), 201


@app.get("/api/media/registry")
@login_required
def media_registry(): return jsonify(db.list_fingerprints(g.user["id"]))


@app.delete("/api/media/registry/<int:fid>")
@login_required
def media_delete(fid): return jsonify({"deleted": True}) if db.delete_fingerprint(g.user["id"], fid) else err("Not found.", 404)


@app.get("/api/model-info")
@login_required
def model_info(): return jsonify({"url": prediction.url_model_info(), "message": message_prediction.info()})


@app.get("/api/dashboard")
@login_required
def dashboard_api(): return jsonify(db.stats(g.user["id"]))


@app.get("/api/history")
@login_required
def history_api():
    t, lab = request.args.get("type") or None, request.args.get("label") or None
    search = (request.args.get("q") or "").strip()[:100] or None
    if t not in (None, "url", "message", "qr", "app", "media"): return err("type must be url, message, qr, app or media.")
    if lab not in (None, "SAFE", "SUSPICIOUS", "MALICIOUS"): return err("label must be SAFE, SUSPICIOUS or MALICIOUS.")
    try: lim = max(1, min(500, int(request.args.get("limit", 100))))
    except ValueError: return err("limit must be an integer.")
    return jsonify(db.history(g.user["id"], lim, t, lab, search))


@app.get("/api/history/<int:sid>")
@login_required
def history_item(sid):
    s = db.get_scan(g.user["id"], sid)   # ownership enforced in SQL; other users' scans look like "not found"
    return jsonify(s) if s else err("Scan not found.", 404)


@app.delete("/api/history")
@login_required
def history_clear(): db.clear(g.user["id"]); return jsonify({"cleared": True})


@app.get("/api/health")
def health():
    m = prediction.model_metrics()
    return jsonify({"status": "ok" if MODEL_OK else "degraded", "model_loaded": MODEL_OK, "database": "sqlite",
                    "model_metrics": m, "message_model": message_prediction.info().get("status")})


@app.errorhandler(404)
def nf(e): return (err("Not found.", 404)) if request.path.startswith("/api/") else (render_template("index.html", page="home"), 404)


@app.errorhandler(413)
def big(e): return err("Request too large.", 413)


@app.errorhandler(500)
def ise(e): return err("Internal server error.", 500)


@app.route("/")
def home(): return render_template("index.html", page="home")
@app.route("/dashboard")
@login_required
def dashboard(): return render_template("dashboard.html", page="dashboard")
@app.route("/scanner/<mode>")
@login_required
def scanner(mode):
    if mode not in ("url", "message", "qr", "app", "media"): return render_template("index.html", page="home"), 404
    return render_template("media.html" if mode == "media" else "scanner.html", page="scan-" + mode, mode=mode)
@app.route("/scanner")
@login_required
def scanner_default(): return render_template("scanner.html", page="scan-url", mode="url")
@app.route("/history")
@login_required
def history_page(): return render_template("history.html", page="history")
@app.route("/awareness")
def awareness(): return render_template("awareness.html", page="awareness")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
