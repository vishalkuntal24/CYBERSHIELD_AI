"""SQLite layer. Every query touching private data takes a user_id and filters by it (ownership enforced here, in the backend)."""
import hashlib, json, os, sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB_PATH = Path(os.environ.get("CYBERSHIELD_DB") or Path(__file__).resolve().parent.parent / "data" / "cybershield.db")
TYPES = ("url", "message", "qr", "app", "media")
THREAT_TYPES = ("url", "message", "qr", "app")   # media checks are copy-matches, not threat verdicts
now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback(); raise
    finally:
        c.close()


def _cols(c, table):
    return {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}   # table is always a constant below


def init_db():
    """Creates tables and safely migrates older databases. Existing scan rows are never deleted;
    rows created before multi-user support keep user_id = NULL (see README: 'Legacy data')."""
    with conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY AUTOINCREMENT, full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE, password_hash TEXT NOT NULL, created_at TEXT NOT NULL, is_demo INTEGER NOT NULL DEFAULT 0)""")
        c.execute("""CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY AUTOINCREMENT, scan_type TEXT NOT NULL,
            input TEXT NOT NULL, risk_score INTEGER NOT NULL, label TEXT NOT NULL, details TEXT NOT NULL, created_at TEXT NOT NULL,
            user_id INTEGER REFERENCES users(id), is_demo INTEGER NOT NULL DEFAULT 0)""")
        c.execute("""CREATE TABLE IF NOT EXISTS fingerprints(id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, name TEXT NOT NULL,
            sha256 TEXT NOT NULL, data TEXT NOT NULL, created_at TEXT NOT NULL, user_id INTEGER REFERENCES users(id))""")
        c.execute("CREATE TABLE IF NOT EXISTS login_attempts(id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT NOT NULL, ip TEXT NOT NULL, created_at TEXT NOT NULL)")
        # --- migration of pre-auth databases (ALTER only adds columns; no data is touched) ---
        if "user_id" not in _cols(c, "scans"): c.execute("ALTER TABLE scans ADD COLUMN user_id INTEGER REFERENCES users(id)")
        if "is_demo" not in _cols(c, "scans"): c.execute("ALTER TABLE scans ADD COLUMN is_demo INTEGER NOT NULL DEFAULT 0")
        if "user_id" not in _cols(c, "fingerprints"): c.execute("ALTER TABLE fingerprints ADD COLUMN user_id INTEGER REFERENCES users(id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_scans_user ON scans(user_id, id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_fp_user ON fingerprints(user_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_attempts ON login_attempts(email, created_at)")


# ---------------- users ----------------
def create_user(full_name, email, password_hash, is_demo=0, created_at=None):
    try:
        with conn() as c:
            return c.execute("INSERT INTO users(full_name,email,password_hash,created_at,is_demo) VALUES(?,?,?,?,?)",
                             (full_name, email.lower(), password_hash, created_at or now(), int(is_demo))).lastrowid
    except sqlite3.IntegrityError:
        return None   # duplicate e-mail


def get_user_by_email(email):
    """Includes password_hash: for the login check ONLY. Never return this to a client."""
    with conn() as c:
        r = c.execute("SELECT * FROM users WHERE email=?", (email.lower(),)).fetchone()
        return dict(r) if r else None


def get_user(uid):
    """Public user record (no hash). pw_fp is a fingerprint that invalidates old sessions after a password change."""
    with conn() as c:
        r = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    if not r: return None
    return {"id": r["id"], "full_name": r["full_name"], "email": r["email"], "created_at": r["created_at"], "is_demo": bool(r["is_demo"]),
            "pw_fp": hashlib.sha256(r["password_hash"].encode()).hexdigest()[:16]}


def update_name(uid, name):
    with conn() as c: c.execute("UPDATE users SET full_name=? WHERE id=?", (name, uid))


def get_password_hash(uid):
    with conn() as c:
        r = c.execute("SELECT password_hash FROM users WHERE id=?", (uid,)).fetchone()
        return r["password_hash"] if r else None


def update_password(uid, pw_hash):
    with conn() as c: c.execute("UPDATE users SET password_hash=? WHERE id=?", (pw_hash, uid))


# ---------------- login throttling (failed attempts only) ----------------
def record_failure(key, ip):
    with conn() as c:
        c.execute("DELETE FROM login_attempts WHERE created_at < ?", ((datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="seconds"),))
        c.execute("INSERT INTO login_attempts(email,ip,created_at) VALUES(?,?,?)", (key[:254], ip[:64], now()))


def failures(key, ip, minutes):
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat(timespec="seconds")
    with conn() as c:
        e = c.execute("SELECT COUNT(*) n, MIN(created_at) oldest FROM login_attempts WHERE email=? AND created_at>=?", (key[:254], cutoff)).fetchone()
        i = c.execute("SELECT COUNT(*) FROM login_attempts WHERE ip=? AND created_at>=?", (ip[:64], cutoff)).fetchone()[0]
    return e["n"], i, e["oldest"]


def clear_failures(key):
    with conn() as c: c.execute("DELETE FROM login_attempts WHERE email=?", (key[:254],))


# ---------------- scans (ALL scoped by user_id) ----------------
def save_scan(user_id, scan_type, text, score, label, details, created_at=None, is_demo=0):
    with conn() as c:
        return c.execute("INSERT INTO scans(user_id,scan_type,input,risk_score,label,details,created_at,is_demo) VALUES(?,?,?,?,?,?,?,?)",
                         (user_id, scan_type, text, score, label, json.dumps(details), created_at or now(), int(is_demo))).lastrowid


def _row(r, full=False):
    d = {"id": r["id"], "type": r["scan_type"], "input": r["input"] if full else r["input"][:120], "risk_score": r["risk_score"],
         "label": r["label"], "created_at": r["created_at"], "demo": bool(r["is_demo"])}
    if full: d["details"] = json.loads(r["details"])
    return d


def history(user_id, limit=100, scan_type=None, label=None, search=None):
    q, a = "SELECT * FROM scans WHERE user_id=?", [user_id]
    if scan_type: q += " AND scan_type=?"; a.append(scan_type)
    if label: q += " AND label=?"; a.append(label)
    if search:
        q += " AND input LIKE ? ESCAPE '\\'"
        a.append("%" + search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
    q += " ORDER BY id DESC LIMIT ?"; a.append(limit)
    with conn() as c: return [_row(r) for r in c.execute(q, a)]


def get_scan(user_id, sid):
    with conn() as c:
        r = c.execute("SELECT * FROM scans WHERE id=? AND user_id=?", (sid, user_id)).fetchone()
        return _row(r, True) if r else None


def clear(user_id):
    with conn() as c: c.execute("DELETE FROM scans WHERE user_id=?", (user_id,))


def stats(user_id):
    with conn() as c:
        by = {t: {"SAFE": 0, "SUSPICIOUS": 0, "MALICIOUS": 0, "total": 0} for t in TYPES}
        for r in c.execute("SELECT scan_type,label,COUNT(*) n FROM scans WHERE user_id=? GROUP BY scan_type,label", (user_id,)):
            if r["scan_type"] in by: by[r["scan_type"]][r["label"]] += r["n"]; by[r["scan_type"]]["total"] += r["n"]
        total = sum(v["total"] for v in by.values())
        allc = {l: sum(by[t][l] for t in THREAT_TYPES) for l in ("SAFE", "SUSPICIOUS", "MALICIOUS")}
        buckets = [0] * 5
        for r in c.execute("SELECT risk_score FROM scans WHERE user_id=? AND scan_type!='media'", (user_id,)): buckets[min(4, r["risk_score"] // 20)] += 1
        daily = [dict(r) for r in c.execute("SELECT substr(created_at,1,10) d, COUNT(*) n FROM scans WHERE user_id=? GROUP BY d ORDER BY d DESC LIMIT 14", (user_id,))][::-1]
        recent = [_row(r) for r in c.execute("SELECT * FROM scans WHERE user_id=? AND label!='SAFE' AND scan_type!='media' ORDER BY id DESC LIMIT 8", (user_id,))]
        demo = c.execute("SELECT COUNT(*) FROM scans WHERE user_id=? AND is_demo=1", (user_id,)).fetchone()[0]
    return {"total_scans": total, "by_type": by, "label_counts": allc, "risk_distribution": {"labels": ["0-19", "20-39", "40-59", "60-79", "80-100"], "counts": buckets},
            "daily_activity": daily, "recent_threats": recent, "demo_count": demo}


def profile_summary(user_id):
    s = stats(user_id)
    with conn() as c:
        last = c.execute("SELECT MAX(created_at) FROM scans WHERE user_id=?", (user_id,)).fetchone()[0]
    threats = s["label_counts"]["SUSPICIOUS"] + s["label_counts"]["MALICIOUS"]
    return {"total": s["total_scans"], "by_type": {t: s["by_type"][t]["total"] for t in TYPES}, "threats_flagged": threats,
            "malicious": s["label_counts"]["MALICIOUS"], "last_scan": last, "demo_count": s["demo_count"]}


# ---------------- media registry (per user) ----------------
def add_fingerprint(user_id, kind, name, sha, data):
    with conn() as c:
        return c.execute("INSERT INTO fingerprints(user_id,kind,name,sha256,data,created_at) VALUES(?,?,?,?,?,?)",
                         (user_id, kind, name, sha, json.dumps(data), now())).lastrowid


def list_fingerprints(user_id, with_data=False):
    with conn() as c: rows = c.execute("SELECT * FROM fingerprints WHERE user_id=? ORDER BY id DESC", (user_id,)).fetchall()
    out = []
    for r in rows:
        d = {"id": r["id"], "kind": r["kind"], "name": r["name"], "sha256": r["sha256"], "created_at": r["created_at"]}
        if with_data: d["data"] = json.loads(r["data"])
        out.append(d)
    return out


def delete_fingerprint(user_id, fid):
    with conn() as c: return c.execute("DELETE FROM fingerprints WHERE id=? AND user_id=?", (fid, user_id)).rowcount > 0


# ---------------- legacy (pre-auth) data ----------------
def legacy_counts():
    with conn() as c:
        return (c.execute("SELECT COUNT(*) FROM scans WHERE user_id IS NULL").fetchone()[0],
                c.execute("SELECT COUNT(*) FROM fingerprints WHERE user_id IS NULL").fetchone()[0])


def claim_legacy(user_id):
    with conn() as c:
        a = c.execute("UPDATE scans SET user_id=? WHERE user_id IS NULL", (user_id,)).rowcount
        b = c.execute("UPDATE fingerprints SET user_id=? WHERE user_id IS NULL", (user_id,)).rowcount
    return a, b


def delete_demo_data(user_id):
    with conn() as c:
        a = c.execute("DELETE FROM scans WHERE user_id=? AND is_demo=1", (user_id,)).rowcount
        c.execute("DELETE FROM fingerprints WHERE user_id=?", (user_id,))
    return a
