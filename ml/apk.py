"""Static analysis of Android apps. APK files are only READ as ZIP archives; nothing is extracted to disk or executed."""
import hashlib, io, re, struct, zipfile
from ml.prediction import label_for

PERMS = {
    "READ_SMS": (15, "Can read your SMS, including OTPs."), "RECEIVE_SMS": (15, "Can intercept incoming SMS/OTPs."),
    "SEND_SMS": (10, "Can send SMS (premium-rate / spreading fraud)."),
    "BIND_ACCESSIBILITY_SERVICE": (25, "Accessibility abuse: can read the screen and tap for you (typical of banking trojans)."),
    "BIND_DEVICE_ADMIN": (20, "Device-admin rights make the app hard to uninstall."),
    "SYSTEM_ALERT_WINDOW": (15, "Can draw fake overlays on top of banking apps."),
    "BIND_NOTIFICATION_LISTENER_SERVICE": (15, "Can read all notifications, including OTP alerts."),
    "REQUEST_INSTALL_PACKAGES": (12, "Can install other apps (dropper behaviour)."),
    "MANAGE_EXTERNAL_STORAGE": (10, "Broad access to all files."), "READ_CALL_LOG": (8, "Can read call history."),
    "PROCESS_OUTGOING_CALLS": (8, "Can monitor/redirect outgoing calls."), "READ_CONTACTS": (8, "Can copy your contacts."),
    "RECORD_AUDIO": (5, "Can record audio."), "CAMERA": (4, "Can use the camera."), "CALL_PHONE": (4, "Can place calls."),
    "ACCESS_BACKGROUND_LOCATION": (6, "Tracks location in the background."), "READ_PHONE_STATE": (4, "Reads phone identity/state."),
    "QUERY_ALL_PACKAGES": (6, "Can list every app installed on your phone."), "DISABLE_KEYGUARD": (6, "Can disable the lock screen."),
    "READ_EXTERNAL_STORAGE": (3, "Reads files on shared storage."), "RECEIVE_BOOT_COMPLETED": (3, "Starts itself when the phone boots."),
    "GET_ACCOUNTS": (4, "Can list accounts on the phone."), "WRITE_SETTINGS": (4, "Can change system settings."),
}
OFFICIAL = {"whatsapp": ("com.whatsapp",), "phonepe": ("com.phonepe.",), "paytm": ("net.one97.paytm",), "bhim": ("in.org.npci.upiapp",),
            "instagram": ("com.instagram.",), "facebook": ("com.facebook.",), "telegram": ("org.telegram.",), "netflix": ("com.netflix.",),
            "spotify": ("com.spotify.",), "youtube": ("com.google.android.youtube",), "truecaller": ("com.truecaller",),
            "amazon": ("in.amazon.", "com.amazon."), "flipkart": ("com.flipkart.",), "gpay": ("com.google.android.apps.nbu.paisa",)}
NAME_RULES = [
    ("Instant-loan / easy-credit theme", 18, r"\b(instant|quick|easy|fast)?\s*loans?\b|cash advance|credit line|payday", "Predatory loan apps often harvest contacts/photos and harass borrowers."),
    ("'Earn money' / investment theme", 18, r"earn (money|daily|cash)|work from home|\binvest|crypto|bitcoin|double your", "Get-rich-quick themes are a classic fraud lure."),
    ("Mod / cracked / hack theme", 20, r"\b(mod|modded|hack|hacked|cracked|crack|premium unlocked|unlimited|cheat|free followers)\b|\bapk\b", "Modified apps are frequently bundled with malware."),
    ("KYC / reward / lottery theme", 20, r"\b(kyc|reward points?|redeem|cashback|lucky|lottery|gift)\b", "Fake KYC/reward apps are used to steal banking details."),
    ("Betting / casino theme", 15, r"\b(betting|casino|satta|teen patti)\b", "Illegal betting apps are common fraud channels."),
]


def brand_check(name, package):
    low = ((name or "") + " " + (package or "")).lower().replace("google pay", "gpay")
    for b, prefixes in OFFICIAL.items():
        if b in low:
            if package and not any(package.startswith(p) for p in prefixes): return b, True
            if not package: return b, False
    return None, False


def score_permissions(perms):
    perms = {p.replace("android.permission.", "").strip() for p in perms}
    inds, score = [], 0
    for p in sorted(perms):
        if p in PERMS:
            w, why = PERMS[p]; score += w
            inds.append({"name": p, "triggered": True, "severity": 3 if w >= 15 else 2 if w >= 8 else 1, "detail": why})
    if perms & {"READ_SMS", "RECEIVE_SMS"} and perms & {"BIND_ACCESSIBILITY_SERVICE", "SYSTEM_ALERT_WINDOW", "BIND_DEVICE_ADMIN"}:
        score += 15
        inds.append({"name": "Banking-trojan permission combination", "triggered": True, "severity": 3,
                     "detail": "SMS access plus overlay/accessibility/admin rights is the classic pattern of banking malware."})
    return score, inds


# ---------- minimal Android binary XML (AXML) reader ----------
def _string_pool(d):
    t, hs, sz = struct.unpack_from("<HHI", d, 0)
    if t != 0x0003: raise ValueError("not AXML")
    pos = hs
    t, hs2, sz2 = struct.unpack_from("<HHI", d, pos)
    if t != 0x0001: raise ValueError("no string pool")
    cnt, _, flags, sstart, _ = struct.unpack_from("<IIIII", d, pos + 8)
    offs = struct.unpack_from("<%dI" % cnt, d, pos + hs2)
    base, utf8, out = pos + sstart, bool(flags & 0x100), []
    for o in offs:
        p = base + o
        if utf8:
            if d[p] & 0x80: p += 1
            p += 1
            l = d[p]; p += 1
            if l & 0x80: l = ((l & 0x7F) << 8) | d[p]; p += 1
            out.append(d[p:p + l].decode("utf-8", "replace"))
        else:
            l = struct.unpack_from("<H", d, p)[0]; p += 2
            if l & 0x8000: l = ((l & 0x7FFF) << 16) | struct.unpack_from("<H", d, p)[0]; p += 2
            out.append(d[p:p + l * 2].decode("utf-16le", "replace"))
    return out, pos + sz2


def parse_manifest(d):
    strings, pos = _string_pool(d)
    res = {"package": None, "version": None, "perms": set()}
    while pos + 8 <= len(d):
        t, hs, sz = struct.unpack_from("<HHI", d, pos)
        if sz < 8: break
        if t == 0x0102:
            name, astart, asize, acount = struct.unpack_from("<IHHH", d, pos + 20)   # after ns(4); attrExt starts at +16
            elem = strings[name] if name < len(strings) else ""
            attrs = {}
            for i in range(acount):
                a = pos + 16 + astart + i * asize
                _, an, raw, _, _, dtype, data = struct.unpack_from("<IIIHBBI", d, a)
                val = strings[raw] if raw != 0xFFFFFFFF and raw < len(strings) else (strings[data] if dtype == 3 and data < len(strings) else None)
                if val is not None and an < len(strings): attrs[strings[an]] = val
            if elem == "manifest": res["package"], res["version"] = attrs.get("package"), attrs.get("versionName")
            if elem.startswith("uses-permission") and "name" in attrs: res["perms"].add(attrs["name"])
            if "permission" in attrs: res["perms"].add(attrs["permission"])
        pos += sz
    return res


def _fallback_perms(d):
    found = set(re.findall(rb"android\.permission\.[A-Z_]+", d))
    u16 = re.compile(rb"(?:a\x00n\x00d\x00r\x00o\x00i\x00d\x00\.\x00p\x00e\x00r\x00m\x00i\x00s\x00s\x00i\x00o\x00n\x00\.\x00(?:[A-Z_]\x00)+)")
    found |= {m.replace(b"\x00", b"") for m in u16.findall(d)}
    return {f.decode() for f in found}


def _finish(r_input, score, inds, summary, facts, mode):
    score = min(100, score)
    if not inds: inds = [{"name": "No high-risk signals", "triggered": False, "severity": 0, "detail": "None of the checked risk signals were found."}]
    return {"type": "app", "mode": mode, "input": r_input, "risk_score": score, "label": label_for(score), "indicators": inds,
            "summary": summary, "facts": facts,
            "disclaimer": "Static heuristic only: permissions alone do not prove malware (many legitimate apps use them), and a low score does not make an app safe. A package name can be faked; only the signing certificate proves who built an app. Install apps only from the official Play Store and check the publisher."}


def analyze_apk(data, filename):
    if not zipfile.is_zipfile(io.BytesIO(data)): raise ValueError("Not a valid APK (it is not a ZIP archive).")
    z = zipfile.ZipFile(io.BytesIO(data)); names = z.namelist()
    if len(names) > 30000: raise ValueError("APK has too many entries.")
    if "AndroidManifest.xml" not in names: raise ValueError("No AndroidManifest.xml found: this is not an Android app package.")
    if z.getinfo("AndroidManifest.xml").file_size > 10_000_000: raise ValueError("Manifest is unusually large.")
    raw = z.read("AndroidManifest.xml")
    try: m = parse_manifest(raw)
    except Exception: m = {"package": None, "version": None, "perms": set()}
    note = ""
    if not m["perms"]:
        m["perms"] = _fallback_perms(raw)
        note = " (permissions read with fallback parser)"
    score, inds = score_permissions(m["perms"])
    dex = [n for n in names if re.fullmatch(r"classes\d*\.dex", n)]
    emb = [n for n in names if n.lower().endswith((".apk", ".dex", ".jar")) and n not in dex]
    if emb:
        score += 20
        inds.append({"name": "Embedded executable payload", "triggered": True, "severity": 3, "detail": "Contains nested app/code files: " + ", ".join(emb[:3]) + " (dropper behaviour)."})
    b, bad = brand_check("", m["package"])
    if b and bad:
        score += 35
        inds.append({"name": "Possible impersonation", "triggered": True, "severity": 3, "detail": f"Package '{m['package']}' mentions '{b}' but does not match the official app's package. Verify on the Play Store."})
    triggered = [i["name"] for i in inds if i["triggered"]]
    summary = ("Risky signals: " + ", ".join(triggered[:5]).lower() + ".") if triggered else "No high-risk permissions or payloads found" + note + "."
    facts = [f"Package: {m['package'] or 'unknown'}", f"Permissions: {len(m['perms'])}", f"Size: {len(data)//1024} KB", "SHA-256: " + hashlib.sha256(data).hexdigest()[:16] + "…"]
    return _finish(f"{filename} ({m['package'] or 'unknown package'})", score, inds, summary, facts, "apk")


def analyze_info(name, package, source, perms_text):
    inds, score = [], 0
    src = {"third_party": (35, "Installed from a website or file outside the Play Store."), "message_link": (45, "APK received via a message or link (WhatsApp/SMS/social media)."),
           "unknown": (15, "Source of the app is unknown.")}.get(source)
    if src: score += src[0]; inds.append({"name": "Risky install source", "triggered": True, "severity": 3, "detail": src[1]})
    text = f"{name} {package or ''}"
    for label, w, rx, why in NAME_RULES:
        m = re.search(rx, text, re.I)
        if m: score += w; inds.append({"name": label, "triggered": True, "severity": 2, "detail": why})
    b, bad = brand_check(name, package)
    if b and bad:
        score += 35; inds.append({"name": "Possible impersonation", "triggered": True, "severity": 3, "detail": f"Uses the brand '{b}' but the package '{package}' is not the official one."})
    elif b:
        inds.append({"name": f"Uses the brand '{b}'", "triggered": True, "severity": 1, "detail": "Package name not given, so impersonation cannot be ruled out. Check the publisher on the Play Store."})
    if perms_text:
        ps, pi = score_permissions(set(re.findall(r"[A-Z][A-Z_]{3,}", perms_text.upper())))
        score += ps; inds += pi
    triggered = [i["name"] for i in inds if i["triggered"]]
    summary = ("Risky signals: " + ", ".join(triggered[:5]).lower() + ".") if triggered else "No risky signals found in the details you gave."
    return _finish(name + (f" ({package})" if package else ""), score, inds, summary, ["Based on details you entered, not on the app file"], "info")
