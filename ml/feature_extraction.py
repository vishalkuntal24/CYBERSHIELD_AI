"""URL feature extraction + human-readable risk indicators."""
import math, re, ipaddress
from collections import Counter
from urllib.parse import urlparse

SUSP_WORDS = ["login", "signin", "verify", "update", "secure", "account", "bank", "confirm",
              "password", "wallet", "billing", "suspend", "unlock", "payment", "alert", "support", "otp", "kyc"]
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "cutt.ly", "rb.gy", "shorturl.at",
              "share.google", "forms.gle", "lnkd.in", "t.ly", "tiny.cc", "buff.ly", "rebrand.ly", "s.id"}  # shorteners / redirectors: real destination hidden
FREE_HOSTS = ("pages.dev", "web.app", "firebaseapp.com", "github.io", "vercel.app", "netlify.app", "weebly.com", "wixsite.com",
              "blogspot.com", "herokuapp.com", "glitch.me", "workers.dev", "godaddysites.com", "000webhostapp.com", "sites.google.com")
LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "4": "a", "7": "t"})
SUSP_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "work", "zip", "icu", "buzz", "rest", "support"}
BRANDS = {"paypal": "paypal.com", "google": "google.com", "microsoft": "microsoft.com", "apple": "apple.com",
          "amazon": "amazon.com", "facebook": "facebook.com", "netflix": "netflix.com", "instagram": "instagram.com",
          "whatsapp": "whatsapp.com", "sbi": "sbi.co.in", "hdfc": "hdfcbank.com", "icici": "icicibank.com",
          "paytm": "paytm.com", "dropbox": "dropbox.com", "linkedin": "linkedin.com"}

FEATURE_NAMES = ["url_length", "host_length", "path_length", "num_dots", "num_hyphens_host", "num_digits",
                 "digit_ratio", "num_subdomains", "has_at", "is_ip_host", "is_https", "susp_word_count",
                 "susp_tld", "is_shortener", "has_punycode", "has_port", "num_params", "host_entropy",
                 "brand_mismatch", "double_slash_path", "num_special",
                 "free_hosting", "typosquat", "path_token_entropy", "longest_segment"]


def normalize(url: str) -> str:
    url = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    return url


def _entropy(s):
    if not s:
        return 0.0
    c = Counter(s)
    return -sum(v / len(s) * math.log2(v / len(s)) for v in c.values())


def _registered_domain(host):
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "gov", "ac", "net"} and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def _is_ip(host):
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return bool(re.fullmatch(r"(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+)){3}", host, re.I))


def _edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _typosquat_brand(host):
    """Look-alike of a brand name (paypa1, rnicrosoft, microsooft) that is not the brand itself."""
    for tok in re.split(r"[.\-]", host):
        if len(tok) < 4: continue
        norm = tok.translate(LEET).replace("rn", "m").replace("vv", "w")
        for b in BRANDS:
            if len(b) < 4 or tok == b: continue
            if norm == b or (len(b) >= 7 and _edit_distance(tok, b) == 1):
                return b
    return None


PIRACY_SUBSTR = ("movierulz", "tamilrockers", "filmyzilla", "123movies", "9xmovies", "hdhub4u", "mp4moviez", "khatrimaza",
                 "vegamovies", "worldfree4u", "thepiratebay", "piratebay", "putlocker", "soap2day", "fmovies", "gomovies", "tamilyogi", "bolly4u")
PIRACY_TOKENS = {"torrent", "torrents", "keygen", "warez", "nulled", "camrip", "hdcam", "1337x"}


def piracy_hit(url):
    """Heuristic: piracy / illegal-download keywords in host or path (such sites are also common malware vectors)."""
    low = normalize(url).lower()
    toks = set(re.split(r"[^a-z0-9]+", low))
    if any(x in low for x in PIRACY_SUBSTR) or toks & PIRACY_TOKENS: return True
    if "crack" in toks and toks & {"download", "free", "full", "serial", "patch", "apk", "software"}: return True
    return "download" in toks and "free" in toks and bool(toks & {"movie", "movies", "film", "hd", "series", "mp4", "webseries"})


def is_apk_link(url):
    return urlparse(normalize(url)).path.lower().endswith(".apk")


LEGIT_LOOKALIKES = {"apply", "ample", "maple", "applet", "apples"}   # ordinary words that are one letter from a brand name


def _within_one(a, b):
    """True if a and b differ by exactly one substitution, insertion, deletion or adjacent swap."""
    if a == b or abs(len(a) - len(b)) > 1: return False
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    sh, lo = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(sh) and sh[i] == lo[i]: i += 1
    return sh[i:] == lo[i + 1:]


def lookalike_brand(host):
    """Rule-only fuzzy look-alike: a host label exactly ONE character away from a brand (googlx, amazom, goggle, googIe).
    Deliberately NOT an ML feature, so already-trained models stay valid. The official brand domains themselves never match."""
    reg = _registered_domain(host)
    for tok in set(re.split(r"[.\-]", host)):
        if len(tok) < 5 or tok in LEGIT_LOOKALIKES: continue
        for b, official in BRANDS.items():
            if len(b) >= 5 and tok != b and reg != official and _within_one(tok, b): return b
    return None


def parse(url):
    u = normalize(url)
    p = urlparse(u)
    host = (p.hostname or "").lower()
    return u, p, host


def _brand_hit(host):
    reg = _registered_domain(host)
    parts = reg.split(".")
    for b, official in BRANDS.items():
        if b in host and reg != official:
            # regional official domains (amazon.in, google.co.uk) are fine; amazon.xyz is not
            if parts[0] == b and (len(parts[-1]) == 2 or parts[-1] == "com"):
                continue
            return b
    return None


def extract_features(url: str) -> dict:
    u, p, host = parse(url)
    path_q = (p.path or "") + ("?" + p.query if p.query else "")
    low = u.lower()
    labels = host.split(".") if host else []
    ip = _is_ip(host)
    reg = _registered_domain(host)
    n_sub = 0 if ip else max(0, len(labels) - len(reg.split(".")))
    tld = labels[-1] if labels else ""
    try:
        port = p.port
    except ValueError:
        port = None
    digits = sum(ch.isdigit() for ch in u)
    return {
        "url_length": len(u), "host_length": len(host), "path_length": len(path_q),
        "num_dots": host.count("."), "num_hyphens_host": host.count("-"), "num_digits": digits,
        "digit_ratio": digits / max(1, len(u)), "num_subdomains": n_sub, "has_at": int("@" in u),
        "is_ip_host": int(ip), "is_https": int(p.scheme == "https"),
        "susp_word_count": sum(w in low for w in SUSP_WORDS), "susp_tld": int(tld in SUSP_TLDS),
        "is_shortener": int(host in SHORTENERS), "has_punycode": int("xn--" in host),
        "has_port": int(port not in (None, 80, 443)), "num_params": len([x for x in p.query.split("&") if x]),
        "host_entropy": _entropy(host), "brand_mismatch": int(_brand_hit(host) is not None),
        "double_slash_path": int("//" in (p.path or "")),
        "num_special": sum(not ch.isalnum() and ch not in "/:.-_" for ch in u),
        "free_hosting": int(any(host == h or host.endswith("." + h) for h in FREE_HOSTS)),
        "typosquat": int(_typosquat_brand(host) is not None),
        "path_token_entropy": max([_entropy(seg) for seg in (p.path or "").split("/") if len(seg) >= 8] or [0.0]),
        "longest_segment": max([len(seg) for seg in (p.path or "").split("/")] or [0]),
    }


def indicators(url: str) -> list:
    """Human-readable indicators (severity 0-3). Explanatory, independent from the ML score."""
    f = extract_features(url)
    u, _, host = parse(url)
    out = []
    def add(name, hit, sev, why, ok):
        out.append({"name": name, "triggered": bool(hit), "severity": sev if hit else 0, "detail": why if hit else ok})
    add("IP address as host", f["is_ip_host"], 3, "Legitimate sites rarely use raw IP addresses.", "Host is a domain name.")
    add("'@' symbol in URL", f["has_at"], 3, "Text before '@' can disguise the real destination.", "No '@' trick found.")
    add("No HTTPS", not f["is_https"], 1, "Connection is not encrypted (HTTPS missing).", "Uses HTTPS (this alone does not prove safety).")
    add("Very long URL", f["url_length"] > 75, 1, f"URL is {f['url_length']} characters long.", "URL length is normal.")
    add("Many subdomains", f["num_subdomains"] >= 3, 2, f"{f['num_subdomains']} subdomain levels can hide the true domain.", "Subdomain depth is normal.")
    add("Hyphens in domain", f["num_hyphens_host"] >= 2, 2, "Multiple hyphens are common in look-alike domains.", "Few/no hyphens in domain.")
    kw = [w for w in SUSP_WORDS if w in u.lower()]
    add("Sensitive keywords", len(kw) >= 2, 2, "Contains: " + ", ".join(kw), "No stacked sensitive keywords.")
    add("Suspicious TLD", f["susp_tld"], 2, "Top-level domain is frequently abused.", "TLD is not on the high-abuse list.")
    add("Link shortener / redirector", f["is_shortener"], 2, "The real destination is hidden behind this link and cannot be verified without opening it. Treat with caution.", "Not a known shortener or redirector.")
    add("Free hosting platform", f["free_hosting"], 2, "Hosted on a free website platform that attackers often abuse.", "Not on a free hosting platform.")
    t = _typosquat_brand(host)
    add("Look-alike (typosquatting)", t, 3, f"Domain imitates the brand '{t}' with swapped or altered characters.", "No look-alike brand spelling found.")
    add("Piracy / illegal-download keywords", piracy_hit(url), 2, "Pirated-content sites are heavily used to spread malware and scams.", "No piracy keywords.")
    add("Direct APK download", is_apk_link(url), 3, "Link downloads an Android app file directly, outside the Play Store.", "Not a direct app-file link.")
    lb = None if t else lookalike_brand(host)
    add("Look-alike brand name (1 character off)", lb, 3, f"Domain is one character away from '{lb}' (e.g. a swapped, missing or changed letter): a classic fake-site trick.", "No near-miss of a known brand name.")
    add("Random-looking path token", f["path_token_entropy"] > 3.3, 1, "Path contains a long random-looking token typical of tracking or redirect links.", "Path looks normal.")
    add("Punycode / look-alike", f["has_punycode"], 3, "Internationalised characters may imitate a real domain.", "No punycode.")
    b = _brand_hit(host)
    add("Brand impersonation", b, 3, f"Mentions '{b}' but is not the official {BRANDS.get(b, '')} domain.", "No brand mismatch found.")
    add("Non-standard port", f["has_port"], 1, "Unusual port number.", "Standard port.")
    add("High-entropy host", f["host_entropy"] > 3.8, 1, "Domain looks randomly generated.", "Domain looks natural.")
    return out


def model_view(url, mode="full"):
    """What the ML model actually sees. Identical at training and inference. It deliberately removes artefacts that differ between datasets
    but say nothing about phishing: scheme (set to http, so 'https' cannot act as a shortcut), port, user-info and a leading 'www.'.
      mode='host': only http://<host>/ (needed when benign data are bare domains, e.g. Tranco)
      mode='full': http://<host><path>?<query>  (used when benign data also contain realistic paths)
    Rule-based indicators and safety floors still inspect the ORIGINAL url (e.g. 'No HTTPS', non-standard port, '@' trick)."""
    u, p, host = parse(url)
    if not host: return normalize(url)
    if host.startswith("www.") and host.count(".") >= 2: host = host[4:]
    if mode == "host": return f"http://{host}/"
    return f"http://{host}{p.path or '/'}" + (f"?{p.query}" if p.query else "")


def features_for_model(url, mode="full"):
    """THE single feature function used by BOTH training and inference (no train/serve mismatch possible)."""
    f = extract_features(model_view(url, mode))
    return {k: f[k] for k in FEATURE_NAMES}
