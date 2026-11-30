"""Management commands for CYBERSHIELD AI.

  python manage.py seed-demo [--reset]     create 3 LOCAL DEMO accounts with sample scan history (safe to re-run)
  python manage.py claim-legacy --email X  assign scans created BEFORE multi-user support to account X
  python manage.py status                  show users and record counts

DEMO ACCOUNTS ARE FOR LOCAL DEMONSTRATION ONLY. Their passwords are public (see README); never use them in production.
"""
import argparse, random, sys, zlib
from datetime import datetime, timedelta, timezone

import cv2, numpy as np
from database import db
from ml import prediction, media
from ml import apk as apkmod
import auth

DEMO_USERS = [("Vishal", "vishal.demo@example.com", "Vishal@Demo123"),
              ("Rahul", "rahul.demo@example.com", "Rahul@Demo123"),
              ("Aman", "aman.demo@example.com", "Aman@Demo123")]

SAFE = ["https://www.wikipedia.org/wiki/Python", "https://github.com/openai", "https://www.google.co.uk", "https://www.amazon.in/dp/B09XYZ",
        "https://accounts.google.com/signin", "https://www.imdb.com/title/tt0111161", "https://docs.python.org/3/", "https://www.bbc.com/news",
        "https://stackoverflow.com/questions", "https://www.nytimes.com", "https://www.coursera.org/learn", "https://www.linkedin.com/feed"]
SUSP = ["https://share.google/Xo4RJYGeGwTtqKj06", "https://forms.gle/AbCdEf123", "https://movierulz-hd.com/watch", "http://free-app-download.xyz/shop.apk",
        "https://bit.ly/3xYzAbC"]
MAL = ["http://paypal-secure-login.xyz/verify", "http://192.168.4.7/login.php", "https://paypa1.com/login", "https://amazon.xyz/login",
       "http://sbi-kyc-update.top/login", "https://rnicrosoft-support.net/verify"]
SCAM_MSG = ["URGENT! Your bank account is blocked. Share the OTP immediately to verify your account: http://bit.ly/x9Kd2",
            "Congratulations! You won a lottery prize of Rs 25,00,000. Pay a processing fee to claim your reward now.",
            "Dear user your KYC will expire today. Install this APK to claim reward: http://x-kyc.xyz/kyc.apk",
            "Your courier is on hold. Pay a small fee via UPI immediately or legal action will follow."]
OK_MSG = ["Hey, are we still meeting for lunch tomorrow at noon?", "Reminder: project review at 4 PM in the main hall.", "Mom says dinner is at 8, please come on time."]
QR = ["http://paypal-secure-login.xyz/verify", "https://www.wikipedia.org", "upi://pay?pa=cashback.rewards@upi&am=4999&cu=INR", "https://www.google.com"]
APPS = [("Instant Loan Cash", "", "message_link", "READ_SMS, READ_CONTACTS"), ("Notes Pro", "com.example.notes", "play_store", ""),
        ("PhonePe Rewards KYC", "com.fake.pe", "third_party", "READ_SMS, SYSTEM_ALERT_WINDOW"), ("Daily Planner", "com.daily.planner", "play_store", "CAMERA")]

# per-user plan: (safe urls, suspicious urls, malicious urls, scam msgs, ok msgs, qr, apps, media checks)
PLANS = {"vishal.demo@example.com": (8, 3, 2, 2, 2, [0, 1], [1, 3], 2),
         "rahul.demo@example.com": (3, 2, 5, 3, 0, [0, 2, 3], [0, 2], 1),
         "aman.demo@example.com": (6, 1, 0, 0, 3, [1], [1], 0)}


def _pic(seed):
    r = np.random.default_rng(seed)
    b = cv2.resize(cv2.GaussianBlur((r.random((60, 80, 3)) * 255).astype(np.uint8), (0, 0), 4), (640, 480), interpolation=cv2.INTER_CUBIC)
    for _ in range(6): cv2.circle(b, (int(r.integers(0, 640)), int(r.integers(0, 480))), int(r.integers(20, 80)), tuple(int(x) for x in r.integers(0, 255, 3)), -1)
    return b


def _png(a): return cv2.imencode(".png", a)[1].tobytes()


def seed_user_scans(uid, email, rng):
    ns, nu, nm, nsm, nok, qrs, apps, nmedia = PLANS[email]
    jobs = []
    for u in rng.sample(SAFE, ns) + rng.sample(SUSP, nu) + rng.sample(MAL, nm): jobs.append(("url", u, prediction.scan_url(u)))
    for m in rng.sample(SCAM_MSG, nsm) + rng.sample(OK_MSG, nok): jobs.append(("message", m, prediction.scan_message(m)))
    for i in qrs: jobs.append(("qr", QR[i], prediction.scan_qr(QR[i])))
    for i in apps: jobs.append(("app", None, apkmod.analyze_info(*APPS[i])))
    if nmedia:   # media: register one original for this demo user, then check a mirrored copy and an unrelated picture
        orig = _pic(zlib.crc32(email.encode()) % 1000)
        a = media.analyze(_png(orig), "original.png", 12)
        db.add_fingerprint(uid, "image", "Demo original photo", a["sha256"], {"frames": a["frames"]})
        rows = db.list_fingerprints(uid, True)
        for name, img in (("copy_of_photo.png", orig[:, ::-1]), ("unrelated.png", _pic(777)))[:nmedia + (1 if nmedia > 1 else 0)][:nmedia]:
            jobs.append(("media", name, media.build_result(media.analyze(_png(np.ascontiguousarray(img)), name), name, rows)))
    rng.shuffle(jobs)
    start = datetime.now(timezone.utc) - timedelta(days=12)
    step = timedelta(days=12) / (len(jobs) + 1)
    for i, (t, text, r) in enumerate(jobs, 1):
        r["demo"] = True
        ts = (start + step * i + timedelta(minutes=rng.randint(0, 300))).isoformat(timespec="seconds")
        db.save_scan(uid, t, text or r["input"], r["risk_score"], r["label"], r, created_at=ts, is_demo=1)
    return len(jobs)


def seed_demo(reset=False):
    prediction.load_model()
    for name, email, pw in DEMO_USERS:
        u = db.get_user_by_email(email)
        uid = u["id"] if u else db.create_user(name, email, auth.hash_pw(pw), is_demo=1)
        created = not u
        if u and not u["is_demo"]:
            print(f"! {email} exists as a REAL account; skipped (not touching it)."); continue
        if reset and u: print(f"  reset: removed {db.delete_demo_data(uid)} seeded scans for {email}")
        have = db.stats(uid)["demo_count"]
        if have:
            print(f"= {email}: already seeded ({have} demo scans), skipped"); continue
        n = seed_user_scans(uid, email, random.Random(email))
        s = db.stats(uid); ub = s["by_type"]["url"]
        print(f"{'+' if created else '~'} {name:7} {email:26} {n:2} scans | URLs {ub['total']} (safe {ub['SAFE']}, susp {ub['SUSPICIOUS']}, mal {ub['MALICIOUS']}) "
              f"msg {s['by_type']['message']['total']} qr {s['by_type']['qr']['total']} app {s['by_type']['app']['total']} media {s['by_type']['media']['total']}")
    print("\nLOCAL DEMO ONLY. Passwords:", ", ".join(f"{e} / {p}" for _, e, p in DEMO_USERS))


def claim_legacy(email):
    u = db.get_user_by_email(email)
    if not u: sys.exit(f"No account with e-mail {email}. Register first.")
    s, f = db.legacy_counts()
    if not (s or f): print("No legacy (ownerless) records found."); return
    a, b = db.claim_legacy(u["id"]); print(f"Assigned {a} scan(s) and {b} registered original(s) to {email}.")


def status():
    with db.conn() as c:
        for r in c.execute("SELECT u.id,u.full_name,u.email,u.is_demo,(SELECT COUNT(*) FROM scans s WHERE s.user_id=u.id) n FROM users u ORDER BY u.id"):
            print(f"#{r['id']} {r['full_name']:15} {r['email']:30} {'DEMO' if r['is_demo'] else 'real'}  scans={r['n']}")
    s, f = db.legacy_counts(); print(f"Legacy ownerless records: {s} scan(s), {f} registered original(s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sd = sub.add_parser("seed-demo"); sd.add_argument("--reset", action="store_true", help="delete and recreate seeded demo data (demo accounts only)")
    cl = sub.add_parser("claim-legacy"); cl.add_argument("--email", required=True)
    sub.add_parser("status")
    a = p.parse_args(); db.init_db()
    {"seed-demo": lambda: seed_demo(a.reset), "claim-legacy": lambda: claim_legacy(a.email), "status": status}[a.cmd]()
