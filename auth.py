"""Authentication: registration, login, logout, profile, CSRF protection, login throttling."""
import hmac, os, re, secrets
from datetime import datetime, timedelta, timezone
from functools import wraps
from flask import Blueprint, abort, flash, g, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from database import db

bp = Blueprint("auth", __name__)
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
HASH_METHOD = "pbkdf2:sha256"
DUMMY_HASH = generate_password_hash("timing-equaliser", method=HASH_METHOD)   # compared when the e-mail is unknown (no timing leak)
WINDOW_MIN, MAX_EMAIL_FAILS, MAX_IP_FAILS = 15, 5, 25
COMMON = {"password", "password1", "password123", "12345678", "123456789", "qwerty123", "iloveyou1", "admin123", "welcome1", "letmein123"}

 
def hash_pw(p): return generate_password_hash(p, method=HASH_METHOD)


# ---------- validation ----------
def clean_name(n):
    n = " ".join((n or "").split())
    if not 2 <= len(n) <= 80: return None, "Full name must be 2-80 characters."
    if re.search(r"[<>\x00-\x1f]", n): return None, "Full name contains invalid characters."
    return n, None


def password_errors(pw, email="", name=""):
    e = []
    if len(pw) < 8: e.append("Password must be at least 8 characters.")
    if len(pw) > 128: e.append("Password must be at most 128 characters.")
    if not re.search(r"[a-z]", pw): e.append("Password needs a lowercase letter.")
    if not re.search(r"[A-Z]", pw): e.append("Password needs an uppercase letter.")
    if not re.search(r"\d", pw): e.append("Password needs a digit.")
    if pw.lower() in COMMON: e.append("That password is too common.")
    local = email.split("@")[0].lower()
    if len(local) >= 4 and local in pw.lower(): e.append("Password must not contain your e-mail name.")
    return e


def safe_next(n):
    return n if n and n.startswith("/") and not n.startswith("//") and "\\" not in n and len(n) < 200 else None


# ---------- csrf ----------
def csrf_token():
    if "csrf" not in session: session["csrf"] = secrets.token_urlsafe(32)
    return session["csrf"]


def login_required(f):
    @wraps(f)
    def w(*a, **k):
        if g.user is None:
            if request.path.startswith("/api/"): return jsonify({"error": "Authentication required."}), 401
            return redirect(url_for("auth.login", next=request.path))
        return f(*a, **k)
    return w


def _secret():
    if os.environ.get("CYBERSHIELD_SECRET"): return os.environ["CYBERSHIELD_SECRET"]
    p = db.DB_PATH.parent / ".secret_key"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text(secrets.token_hex(32))
        try: os.chmod(p, 0o600)
        except OSError: pass
    return p.read_text().strip()


def init_app(app):
    app.secret_key = _secret()
    app.config.update(SESSION_COOKIE_NAME="cybershield_session", SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                      SESSION_COOKIE_SECURE=os.environ.get("CYBERSHIELD_HTTPS") == "1", PERMANENT_SESSION_LIFETIME=timedelta(hours=8))
    app.register_blueprint(bp)

    @app.before_request
    def _load_user():
        g.user = None
        uid = session.get("uid")
        if uid is not None:
            u = db.get_user(uid)
            if u and hmac.compare_digest(u["pw_fp"], session.get("pf", "")): g.user = u
            else: session.clear()

    @app.before_request
    def _csrf():
        if request.path.startswith("/api/") and g.user is None and request.path != "/api/health":
            return jsonify({"error": "Authentication required."}), 401   # unauthenticated API access -> 401 before anything else
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            sent = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
            if not sent or not hmac.compare_digest(sent, session.get("csrf", "")):
                if request.path.startswith("/api/"): return jsonify({"error": "Invalid or missing CSRF token. Reload the page."}), 403
                return render_template("error.html", message="Your session expired or the form was invalid. Please go back and try again."), 400

    @app.context_processor
    def _ctx(): return {"current_user": g.get("user"), "csrf_token": csrf_token}

    @app.after_request
    def _nocache(r):
        if not request.path.startswith("/static/"):   # private pages must not be shown from the browser cache after logout
            r.headers["Cache-Control"] = "no-store, max-age=0"; r.headers["Pragma"] = "no-cache"
        return r


def _wait_minutes(oldest):
    if not oldest: return WINDOW_MIN
    left = timedelta(minutes=WINDOW_MIN) - (datetime.now(timezone.utc) - datetime.fromisoformat(oldest))
    return max(1, int(left.total_seconds() // 60) + 1)


# ---------- routes ----------
@bp.route("/register", methods=["GET", "POST"])
def register():
    if g.user: return redirect(url_for("dashboard"))
    form, errors = {"full_name": "", "email": ""}, []
    if request.method == "POST":
        raw_name, email = request.form.get("full_name", ""), request.form.get("email", "").strip().lower()
        pw, pw2 = request.form.get("password", ""), request.form.get("confirm_password", "")
        form = {"full_name": raw_name[:80], "email": email[:254]}
        name, e = clean_name(raw_name)
        if e: errors.append(e)
        if not EMAIL_RE.match(email) or len(email) > 254: errors.append("Enter a valid e-mail address.")
        errors += password_errors(pw, email, raw_name)
        if pw != pw2: errors.append("Password and confirm password do not match.")
        if not errors:
            if db.create_user(name, email, hash_pw(pw)) is None: errors.append("An account with this e-mail already exists.")
            else:
                flash("Account created successfully. Please sign in.", "ok")
                return redirect(url_for("auth.login"))
    return render_template("register.html", errors=errors, form=form, page="register"), (400 if errors else 200)


@bp.route("/login", methods=["GET", "POST"])
def login():
    nxt = safe_next(request.values.get("next"))
    if g.user: return redirect(nxt or url_for("dashboard"))
    error, email, status = None, "", 200
    if request.method == "POST":
        email, pw, ip = request.form.get("email", "").strip().lower()[:254], request.form.get("password", ""), (request.remote_addr or "?")
        fe, fi, oldest = db.failures(email, ip, WINDOW_MIN)
        if fe >= MAX_EMAIL_FAILS or fi >= MAX_IP_FAILS:
            error, status = f"Too many failed attempts. Try again in about {_wait_minutes(oldest)} minute(s).", 429
        else:
            u = db.get_user_by_email(email) if EMAIL_RE.match(email) else None
            ok = check_password_hash(u["password_hash"] if u else DUMMY_HASH, pw[:200]) and u is not None
            if ok:
                db.clear_failures(email)
                session.clear(); session["uid"] = u["id"]; session["pf"] = db.get_user(u["id"])["pw_fp"]; session.permanent = True
                return redirect(nxt or url_for("dashboard"))
            db.record_failure(email, ip)
            error, status = "Invalid email or password.", 401
    return render_template("login.html", error=error, email=email, next=nxt or "", page="login"), status


@bp.route("/logout", methods=["GET", "POST"])
def logout():
    session.clear()
    flash("You have been logged out.", "ok")
    return redirect(url_for("auth.login"))


@bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    errors = {"name": [], "password": []}
    if request.method == "POST":
        action = request.form.get("action")
        if action == "name":
            n, e = clean_name(request.form.get("full_name", ""))
            if e: errors["name"].append(e)
            else: db.update_name(g.user["id"], n); flash("Name updated.", "ok"); return redirect(url_for("auth.profile"))
        elif action == "password":
            key, ip = "chg:" + g.user["email"], request.remote_addr or "?"
            cur, new, new2 = request.form.get("current_password", ""), request.form.get("new_password", ""), request.form.get("confirm_password", "")
            if db.failures(key, ip, WINDOW_MIN)[0] >= MAX_EMAIL_FAILS: errors["password"].append("Too many failed attempts. Try again later.")
            elif not check_password_hash(db.get_password_hash(g.user["id"]), cur[:200]):
                db.record_failure(key, ip); errors["password"].append("Current password is incorrect.")
            else:
                errors["password"] += password_errors(new, g.user["email"], g.user["full_name"])
                if new != new2: errors["password"].append("New password and confirmation do not match.")
                if new == cur: errors["password"].append("New password must differ from the current one.")
                if not errors["password"]:
                    db.update_password(g.user["id"], hash_pw(new)); db.clear_failures(key)
                    session["pf"] = db.get_user(g.user["id"])["pw_fp"]   # keep THIS session; all other sessions are invalidated
                    flash("Password changed. Other sessions were signed out.", "ok"); return redirect(url_for("auth.profile"))
        else: abort(400)
    return render_template("profile.html", page="profile", errors=errors, summary=db.profile_summary(g.user["id"])), (400 if any(errors.values()) else 200)
