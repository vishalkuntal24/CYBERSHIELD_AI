"""Media copy checker: perceptual fingerprints (dHash + pHash) of images and video frames.
Finds copies of files YOU registered (even resized / re-compressed / mirrored). It cannot decide copyright status of arbitrary media."""
import hashlib, io, os, tempfile
import cv2, numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = 50_000_000
IMG_FMT = {"PNG", "JPEG", "WEBP", "BMP", "GIF"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_IMG, MAX_VID = 25 * 1024 * 1024, 100 * 1024 * 1024
LIKELY, POSSIBLE = 0.88, 0.78


def _int(bits): return int("".join("1" if b else "0" for b in bits), 2)


def _dhash(g):
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return _int((s[:, 1:] > s[:, :-1]).flatten())


def _phash(g):
    s = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s)[:8, :8].flatten()
    return _int(d > np.median(d[1:]))


def fingerprint(g):
    if g.std() < 4: return None   # flat/black frame carries no information
    m = np.ascontiguousarray(g[:, ::-1])
    return {k: format(v, "016x") for k, v in (("d", _dhash(g)), ("p", _phash(g)), ("dm", _dhash(m)), ("pm", _phash(m)))}


def _ham(a, b): return bin(int(a, 16) ^ int(b, 16)).count("1")


def sim(q, s):
    """Similarity 0-1 between query fp and stored fp; also tries the mirrored query (flip evasion)."""
    return max(1 - (_ham(q["d"], s["d"]) + _ham(q["p"], s["p"])) / 128, 1 - (_ham(q["dm"], s["d"]) + _ham(q["pm"], s["p"])) / 128)


def analyze(data, filename, n_frames=8):
    sha = hashlib.sha256(data).hexdigest(); ext = os.path.splitext(filename.lower())[1]; kind = None
    try:
        Image.open(io.BytesIO(data)).verify(); im = Image.open(io.BytesIO(data))
        if im.format in IMG_FMT: kind = "image"
    except Exception: pass
    if kind == "image":
        if len(data) > MAX_IMG: raise ValueError("Image is larger than 25 MB.")
        ex = im.getexif()
        meta = {k: str(ex.get(t)) for k, t in (("artist", 315), ("copyright", 33432), ("software", 305), ("camera", 272)) if ex.get(t)}
        fp = fingerprint(np.array(im.convert("L")))
        if not fp: raise ValueError("Image is blank/flat, nothing to fingerprint.")
        return {"kind": "image", "sha256": sha, "size": len(data), "width": im.width, "height": im.height, "frames": [fp], "meta": meta}
    if ext not in VIDEO_EXT: raise ValueError("Unsupported file. Use JPG/PNG/WEBP/BMP images or MP4/AVI/MOV/MKV/WEBM videos.")
    if len(data) > MAX_VID: raise ValueError("Video is larger than 100 MB.")
    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f: f.write(data)
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not cap.isOpened() or n <= 0: raise ValueError("Could not read this video file.")
        w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(cv2.CAP_PROP_FPS) or 0
        frames = []
        for pos in np.linspace(0.04, 0.96, n_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos * (n - 1)))
            ok, fr = cap.read()
            if ok:
                fp = fingerprint(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
                if fp: frames.append(fp)
        cap.release()
    finally:
        os.unlink(path)
    if len(frames) < 2: raise ValueError("Could not extract enough usable frames from this video.")
    return {"kind": "video", "sha256": sha, "size": len(data), "width": w, "height": h, "frames": frames, "meta": {},
            "duration": round(n / fps, 1) if fps else None}


def compare(a, rows):
    out = []
    for r in rows:
        s = r["data"]
        if r["sha256"] == a["sha256"]: out.append({"id": r["id"], "name": r["name"], "kind": r["kind"], "similarity": 1.0, "exact": True}); continue
        if a["kind"] == "image":
            v = max(sim(a["frames"][0], f) for f in s["frames"])
        elif r["kind"] == "video":
            v = float(np.mean([max(sim(q, f) for f in s["frames"]) for q in a["frames"]]))
        else:
            continue
        out.append({"id": r["id"], "name": r["name"], "kind": r["kind"], "similarity": round(v, 4), "exact": False})
    return sorted(out, key=lambda x: -x["similarity"])


def build_result(a, filename, rows):
    ms = compare(a, rows)
    best = ms[0]["similarity"] if ms else 0.0
    score = int(round(best * 100)) if ms else 0
    if best >= LIKELY: label, disp = "MALICIOUS", "LIKELY COPY"
    elif best >= POSSIBLE: label, disp = "SUSPICIOUS", "POSSIBLE MATCH"
    else: label, disp = "SAFE", "NO MATCH"
    inds = []
    for m in ms[:3]:
        if m["similarity"] >= POSSIBLE:
            inds.append({"name": f"Matches your original: {m['name']}", "triggered": True, "severity": 3,
                         "detail": ("Identical file (same SHA-256)." if m["exact"] else f"Perceptual similarity {round(m['similarity']*100)}% to your registered {m['kind']}.")})
    if not inds:
        inds.append({"name": "No match in your registry" if ms else "Registry is empty", "triggered": False, "severity": 0,
                     "detail": f"Closest similarity {score}%. " + ("" if ms else "Register your originals first, then check suspicious files.")})
    if a["meta"].get("copyright") or a["meta"].get("artist"):
        inds.append({"name": "Embedded copyright/author metadata", "triggered": True, "severity": 1,
                     "detail": "File claims: " + "; ".join(f"{k}: {v}" for k, v in a["meta"].items() if k in ("artist", "copyright"))})
    elif a["kind"] == "image":
        inds.append({"name": "No author/copyright metadata", "triggered": False, "severity": 0, "detail": "Metadata may have been stripped, or never existed. This is not proof either way."})
    summary = {"LIKELY COPY": "This file looks like a copy of one of your registered originals.", "POSSIBLE MATCH": "Partly similar to one of your originals; review manually.",
               "NO MATCH": "No similarity to your registered originals."}[disp]
    facts = [a["kind"].capitalize(), f"{a['width']}x{a['height']}"] + ([f"{a['duration']}s"] if a.get("duration") else []) + ["SHA-256: " + a["sha256"][:16] + "…"]
    return {"type": "media", "input": filename, "risk_score": score, "label": label, "display_label": disp, "indicators": inds, "summary": summary, "facts": facts,
            "disclaimer": "This only compares against files you registered. 'No match' does NOT mean the file is original or licensed, and a match is a similarity estimate, not legal proof of piracy. Never accuse anyone based on this alone."}
