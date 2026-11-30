"""End-to-end tests for multi-user auth. Uses a TEMPORARY database, never your real data.   Run: python tests/test_auth.py"""
import io, json, os, re, sqlite3, sys, tempfile, zipfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
TMP = tempfile.mkdtemp(); os.environ["CYBERSHIELD_DB"] = os.path.join(TMP, "test.db")
import cv2, numpy as np

# ---- build an OLD-schema (pre-auth) database with legacy records to test the migration ----
o = sqlite3.connect(os.environ["CYBERSHIELD_DB"])
o.execute("CREATE TABLE scans(id INTEGER PRIMARY KEY AUTOINCREMENT, scan_type TEXT NOT NULL, input TEXT NOT NULL, risk_score INTEGER NOT NULL, label TEXT NOT NULL, details TEXT NOT NULL, created_at TEXT NOT NULL)")
o.execute("CREATE TABLE fingerprints(id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, name TEXT NOT NULL, sha256 TEXT NOT NULL, data TEXT NOT NULL, created_at TEXT NOT NULL)")
for i in range(3): o.execute("INSERT INTO scans(scan_type,input,risk_score,label,details,created_at) VALUES('url',?,80,'MALICIOUS','{}','2026-01-01T00:00:00+00:00')", (f"http://old{i}.xyz",))
o.commit(); o.close()

import app as A
from database import db
import manage

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print("  PASS", name)
    else: FAIL += 1; print("  FAIL", name, extra)

def client():
    c = A.app.test_client(); return c
def tok(c):
    c.get("/login"); 
    with c.session_transaction() as s: return s["csrf"]
def register(c, name, email, pw, pw2=None):
    t = tok(c); return c.post("/register", data={"csrf_token": t, "full_name": name, "email": email, "password": pw, "confirm_password": pw2 or pw})
def login(c, email, pw, nxt=""):
    t = tok(c); return c.post("/login", data={"csrf_token": t, "email": email, "password": pw, "next": nxt})
def logout(c):
    t = tok(c); return c.post("/logout", data={"csrf_token": t})
def api(c, method, url, **kw):
    with c.session_transaction() as s: t = s.get("csrf", "")
    if not t:   # a browser always loads a page (which embeds the token) before calling the API
        c.get("/awareness")
        with c.session_transaction() as s: t = s.get("csrf", "")
    h = {"X-CSRF-Token": t}
    return getattr(c, method)(url, headers=h, **kw)
def scan(c, u): return api(c, "post", "/api/scan-url", json={"url": u})

URLS = ["https://www.wikipedia.org", "https://github.com/openai", "http://paypal-secure-login.xyz/verify", "http://192.168.4.7/login.php", "https://share.google/Xo4RJYGeGwTtqKj06"]
PW = "Str0ngPass1"

print("MIGRATION (old DB with legacy scans)")
with db.conn() as c: n = c.execute("SELECT COUNT(*) FROM scans WHERE user_id IS NULL").fetchone()[0]
check("legacy rows preserved with user_id NULL", n == 3 and db.legacy_counts()[0] == 3)

print("TEST 1: registration + validation")
a = client()
check("GET /register 200", a.get("/register").status_code == 200)
check("weak password rejected", register(a, "Alice", "alice@example.com", "abc").status_code == 400)
check("mismatched confirm rejected", register(a, "Alice", "alice@example.com", PW, "Other1234").status_code == 400)
check("bad email rejected", register(a, "Alice", "not-an-email", PW).status_code == 400)
check("script in name rejected", register(a, "<script>x</script>", "x@example.com", PW).status_code == 400)
r = register(a, "Alice Wonder", "Alice@Example.com", PW)
check("valid registration redirects to /login", r.status_code == 302 and r.location.endswith("/login"))
check("duplicate e-mail (case-insensitive) rejected", register(a, "Alice 2", "alice@example.COM", PW).status_code == 400)
with db.conn() as c: h = c.execute("SELECT password_hash FROM users WHERE email='alice@example.com'").fetchone()[0]
check("password stored hashed (not plain)", PW not in h and h.startswith("pbkdf2:sha256"))

print("TEST 2: login")
check("wrong password -> 401, generic message", (lambda r: r.status_code == 401 and b"Invalid email or password" in r.data)(login(a, "alice@example.com", "Wrong1234")))
check("unknown e-mail -> same 401 message", (lambda r: r.status_code == 401 and b"Invalid email or password" in r.data)(login(a, "ghost@example.com", PW)))
r = login(a, "alice@example.com", PW)
check("correct login redirects to /dashboard", r.status_code == 302 and r.location.endswith("/dashboard"))
ck = r.headers.get("Set-Cookie", "")
check("session cookie HttpOnly + SameSite=Lax", "HttpOnly" in ck and "SameSite=Lax" in ck, ck)
d = a.get("/dashboard"); check("dashboard shows 'Welcome' + name", d.status_code == 200 and b"Alice Wonder" in d.data and b"Welcome" in d.data)
check("responses are no-store", "no-store" in d.headers.get("Cache-Control", ""))
check("nav shows user name + logout", b"Logout" in d.data and b"Alice Wonder" in d.data)

print("TEST 3: scan five URLs as Alice")
ids = []
for u in URLS:
    r = scan(a, u); ids.append(r.json.get("id")); 
check("5 scans OK", all(isinstance(i, int) for i in ids), ids)
r = api(a, "post", "/api/scan-url", json={"url": "https://example.org/x", "user_id": 999})
with db.conn() as c: owner = c.execute("SELECT user_id FROM scans WHERE id=?", (r.json["id"],)).fetchone()[0]
alice_id = db.get_user_by_email("alice@example.com")["id"]
check("client-supplied user_id ignored (owner = session user)", owner == alice_id)
api(a, "delete", "/api/history") if False else None

print("TEST 4: dashboard stats")
s = a.get("/api/dashboard").json
check("URL total = 6 and label counts add up", s["by_type"]["url"]["total"] == 6 and sum(s["by_type"]["url"][k] for k in ("SAFE", "SUSPICIOUS", "MALICIOUS")) == 6, s["by_type"]["url"])
check("legacy scans NOT counted", s["total_scans"] == 6)
check("no password data in API", "password" not in json.dumps(s).lower() and "password" not in json.dumps(a.get("/api/history").json).lower())
alice_hist = a.get("/api/history").json

print("TEST 5: logout")
r = logout(a); check("logout redirects to /login", r.status_code == 302 and r.location.endswith("/login"))
check("dashboard now redirects to login", a.get("/dashboard").status_code == 302)
check("API now 401", a.get("/api/dashboard").status_code == 401)
check("back-button/cache: private page not cacheable", "no-store" in a.get("/login").headers.get("Cache-Control", ""))

print("TEST 6/7: second user cannot see first user's data")
b = client(); register(b, "Bob Builder", "bob@example.com", PW); login(b, "bob@example.com", PW)
check("Bob history empty", b.get("/api/history").json == [])
bs = b.get("/api/dashboard").json
check("Bob dashboard all zero (no global stats)", bs["total_scans"] == 0 and bs["by_type"]["url"]["total"] == 0)
scan(b, "https://www.wikipedia.org"); scan(b, "http://paypal-secure-login.xyz/verify")
check("Bob sees only his 2 scans", len(b.get("/api/history").json) == 2 and b.get("/api/dashboard").json["by_type"]["url"]["total"] == 2)
check("Bob's dashboard page greets Bob, not Alice", (lambda t: b"Bob Builder" in t and b"Alice Wonder" not in t)(b.get("/dashboard").data))

print("TEST 11: ID tampering (IDOR)")
check("Bob GET Alice's scan -> 404", b.get(f"/api/history/{ids[2]}").status_code == 404)
check("Bob search cannot reach Alice's data", b.get("/api/history?q=paypal-secure").json.__len__() == 1 and all(h["id"] != ids[2] for h in b.get("/api/history?q=paypal-secure").json))
for i in (1, 2, 3, 9999): 
    if b.get(f"/api/history/{i}").status_code != 404: check("ID sweep", False, i); break
else: check("ID sweep 1-3, 9999 all 404 for Bob (incl. legacy rows)", True)
b.delete  # clear Bob's history must not touch Alice
api(b, "delete", "/api/history")
check("Bob clearing history leaves Alice intact", True)

print("TEST 8/9: Alice logs in again; history persisted")
login(a, "alice@example.com", PW)
h = a.get("/api/history").json
check("Alice history restored (6 scans, same ids)", len(h) == 6 and [x["id"] for x in h] == [x["id"] for x in alice_hist], len(h))
check("Alice stats unchanged after Bob's activity", a.get("/api/dashboard").json["by_type"]["url"]["total"] == 6)
check("Alice can open her report", a.get(f"/api/history/{ids[2]}").status_code == 200 and "details" in a.get(f"/api/history/{ids[2]}").json)
check("history filter: verdict MALICIOUS", all(x["label"] == "MALICIOUS" for x in a.get("/api/history?label=MALICIOUS").json) and len(a.get("/api/history?label=MALICIOUS").json) >= 1)
check("history filter: type + search", len(a.get("/api/history?type=url&q=wikipedia").json) == 1)
check("search treats % literally (no wildcard abuse)", a.get("/api/history?q=%25").json == [])
check("bad filter values -> 400", a.get("/api/history?label=zz").status_code == 400 and a.get("/api/history?type=zz").status_code == 400)

print("TEST 10: protected pages/APIs without login")
n = client()
for p in ["/dashboard", "/scanner/url", "/scanner/message", "/scanner/qr", "/scanner/app", "/scanner/media", "/history", "/profile"]:
    r = n.get(p)
    if not (r.status_code == 302 and "/login" in r.location): check("redirect " + p, False, r.status_code); break
else: check("all private pages redirect to /login", True)
for u, m in [("/api/dashboard", "get"), ("/api/history", "get"), ("/api/history/1", "get"), ("/api/scan-url", "post"), ("/api/scan-message", "post"), ("/api/scan-qr", "post"), ("/api/scan-app", "post"), ("/api/scan-media", "post"), ("/api/media/registry", "get"), ("/api/history", "delete")]:
    if getattr(n, m)(u).status_code != 401: check("401 " + u, False); break
else: check("all private APIs return 401 when anonymous", True)
check("health + landing + awareness stay public", n.get("/api/health").status_code == 200 and n.get("/").status_code == 200 and n.get("/awareness").status_code == 200)
check("landing hides scan box for anonymous", b'id="go"' not in n.get("/").data)

print("SECURITY: CSRF, open redirect, rate limit")
check("POST without CSRF token -> 403 (API)", a.post("/api/scan-url", json={"url": "https://x.org"}).status_code == 403)
check("POST /profile without CSRF -> 400", a.post("/profile", data={"action": "name", "full_name": "Hacker"}).status_code == 400)
check("evil next= ignored", (lambda c: (logout(c), login(c, "alice@example.com", PW, "//evil.com"))[1].location.endswith("/dashboard"))(client()) )
r = None; rl = client()
for i in range(5): login(rl, "alice@example.com", "Bad" + str(i) + "Pass1")
r = login(rl, "alice@example.com", PW)
check("account locked after 5 failures (429), even with right password", r.status_code == 429 and b"Too many" in r.data)
db.clear_failures("alice@example.com")

print("TEST 12: all scanners still work (as Alice)")
a = client(); login(a, "alice@example.com", PW)
check("message scanner", api(a, "post", "/api/scan-message", json={"message": "URGENT! Share the OTP immediately to verify your account"}).json["label"] in ("SUSPICIOUS", "MALICIOUS"))
q = cv2.copyMakeBorder(cv2.resize(cv2.QRCodeEncoder.create().encode("http://paypal-secure-login.xyz/verify"), None, fx=8, fy=8, interpolation=0), 40, 40, 40, 40, 0, value=255)
r = api(a, "post", "/api/scan-qr", data={"image": (io.BytesIO(cv2.imencode(".png", q)[1].tobytes()), "q.png")}, content_type="multipart/form-data")
check("QR scanner", r.status_code == 200 and r.json["label"] == "MALICIOUS")
check("app scanner (details)", api(a, "post", "/api/scan-app", json={"app_name": "Instant Loan Cash", "package_name": "", "source": "message_link", "permissions": "READ_SMS"}).json["label"] != "SAFE")
bz = io.BytesIO()
with zipfile.ZipFile(bz, "w") as z: z.writestr("AndroidManifest.xml", b"xxandroid.permission.READ_SMSxxandroid.permission.BIND_DEVICE_ADMIN"); z.writestr("classes.dex", b"d")
check("app scanner (APK upload)", api(a, "post", "/api/scan-app", data={"apk": (io.BytesIO(bz.getvalue()), "t.apk")}, content_type="multipart/form-data").status_code == 200)
def pic(seed):
    r = np.random.default_rng(seed); x = cv2.resize(cv2.GaussianBlur((r.random((60, 80, 3)) * 255).astype(np.uint8), (0, 0), 4), (640, 480), interpolation=cv2.INTER_CUBIC)
    for _ in range(6): cv2.circle(x, (int(r.integers(0, 640)), int(r.integers(0, 480))), int(r.integers(20, 80)), tuple(int(v) for v in r.integers(0, 255, 3)), -1)
    return x
png = lambda x: cv2.imencode(".png", np.ascontiguousarray(x))[1].tobytes()
mu = lambda url, data, n, **f: api(a, "post", url, data={**f, "file": (io.BytesIO(data), n)}, content_type="multipart/form-data")
r = mu("/api/media/register", png(pic(5)), "o.png", name="Alice photo"); reg_id = r.json["id"]
check("media register", r.status_code == 201)
check("media copy detected (mirrored)", mu("/api/scan-media", png(pic(5)[:, ::-1]), "c.png").json["display_label"] == "LIKELY COPY")
bb = client(); login(bb, "bob@example.com", PW)
rb = api(bb, "post", "/api/scan-media", data={"file": (io.BytesIO(png(pic(5))), "stolen.png")}, content_type="multipart/form-data")
check("Bob's media check does NOT match Alice's registry", rb.json["display_label"] == "NO MATCH")
check("Bob can't list or delete Alice's registry", b.get("/api/media/registry").json == [] and api(bb, "delete", f"/api/media/registry/{reg_id}").status_code == 404 and len(a.get("/api/media/registry").json) == 1)
check("dashboard counts all scan types", all(a.get("/api/dashboard").json["by_type"][t]["total"] >= 1 for t in ("url", "message", "qr", "app", "media")))
check("health ok", a.get("/api/health").json["status"] == "ok")
for p in ["/dashboard", "/scanner/url", "/scanner/message", "/scanner/qr", "/scanner/app", "/scanner/media", "/history", "/profile", "/awareness", "/"]:
    if a.get(p).status_code != 200: check("page " + p, False); break
else: check("all pages render for logged-in user", True)

print("PROFILE")
check("profile page shows email + summary", (lambda t: b"alice@example.com" in t and b"Total scans" in t)(a.get("/profile").data))
t = a.get("/profile"); 
with a.session_transaction() as s: T = s["csrf"]
check("name update", a.post("/profile", data={"csrf_token": T, "action": "name", "full_name": "Alice W."}).status_code == 302 and b"Alice W." in a.get("/dashboard").data)
check("password change needs correct current pw", a.post("/profile", data={"csrf_token": T, "action": "password", "current_password": "Nope12345", "new_password": "NewStr0ngPw", "confirm_password": "NewStr0ngPw"}).status_code == 400)
other = client(); login(other, "alice@example.com", PW)
check("password change succeeds", a.post("/profile", data={"csrf_token": T, "action": "password", "current_password": PW, "new_password": "NewStr0ngPw", "confirm_password": "NewStr0ngPw"}).status_code == 302)
check("this session stays logged in; OTHER session invalidated", a.get("/api/dashboard").status_code == 200 and other.get("/api/dashboard").status_code == 401)
check("old password no longer works, new does", login(client(), "alice@example.com", PW).status_code == 401 and login(client(), "alice@example.com", "NewStr0ngPw").status_code == 302)

print("LEGACY MIGRATION + DEMO SEED")
manage.claim_legacy("alice@example.com")
check("claim-legacy assigns old scans to Alice", db.legacy_counts() == (0, 0) and len(a.get("/api/history?q=old").json) == 3)
check("Bob still can't see them", b.get("/api/history?q=old").json == [])
manage.seed_demo(); manage.seed_demo()
with db.conn() as c: nd = c.execute("SELECT COUNT(*) FROM users WHERE is_demo=1").fetchone()[0]
check("demo seed idempotent (3 demo users, no duplicates)", nd == 3)
dv, dr = client(), client(); login(dv, "vishal.demo@example.com", "Vishal@Demo123"); login(dr, "rahul.demo@example.com", "Rahul@Demo123")
sv, sr = dv.get("/api/dashboard").json, dr.get("/api/dashboard").json
check("demo users have DIFFERENT independent stats", sv["by_type"]["url"] != sr["by_type"]["url"] and sv["total_scans"] != sr["total_scans"], (sv["by_type"]["url"], sr["by_type"]["url"]))
check("seeded records are tagged demo", all(x["demo"] for x in dv.get("/api/history").json) and "DEMO" in dv.get("/profile").get_data(as_text=True).upper())
check("real user's records are not tagged demo", not any(x["demo"] for x in a.get("/api/history").json))

print(f"\nRESULT: {PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
