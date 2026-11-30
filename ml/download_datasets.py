"""Download the RAW public datasets into data/raw/. Only list/text files are downloaded; no URL inside them is ever visited.

  python ml/download_datasets.py                 # all four
  python ml/download_datasets.py --only sms tranco
  python ml/download_datasets.py --validate-only # register + validate files you placed manually

PhishTank: set PHISHTANK_USERNAME (sent as User-Agent 'phishtank/<username>', required by PhishTank) and, strongly recommended,
PHISHTANK_APP_KEY (free key from phishtank.org; without it only a few downloads per day are allowed). Keys are read from the environment only.
Existing raw files are never overwritten unless --force is given; then the old file is moved to data/raw/archive/ first."""
import argparse, bz2, csv, gzip, hashlib, io, json, os, shutil, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib import error, request

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
csv.field_size_limit(2 ** 31 - 1)
MAX_BYTES = 250 * 1024 * 1024

SPECS = {
    "phishtank": {"file": "phishtank.csv", "license": "PhishTank data: see https://phishtank.org/ (attribution to PhishTank; terms of use apply)",
                  "manual": "Register at https://phishtank.org/developer_info.php, then download online-valid.csv (or .csv.gz) and save it as data/raw/phishtank.csv"},
    "tranco": {"file": "tranco.csv", "license": "Tranco list (Le Pochat et al., NDSS 2019); built from Cisco Umbrella, Majestic (CC BY 3.0), CrUX (CC BY-SA 4.0), Cloudflare Radar (CC BY-NC 4.0). Cite the paper; note the non-commercial component.",
               "manual": "Download the list from https://tranco-list.eu/ (CSV: rank,domain) and save it as data/raw/tranco.csv. Note the list ID shown on the site for reproducibility."},
    "sms": {"file": "sms_spam_collection.tsv", "license": "CC BY 4.0 - Almeida & Hidalgo (2011), UCI ML Repository, doi:10.24432/C5CC84",
            "manual": "Download from https://archive.ics.uci.edu/dataset/228/sms+spam+collection, unzip, and save the 'SMSSpamCollection' file as data/raw/sms_spam_collection.tsv"},
    "websites": {"file": "phishing_and_benign_websites.tsv", "license": "Listed as open access on Zenodo (record 5807622); confirm the exact licence on that page. Cite Mowar & Jain, CyberSA 2021, doi:10.1109/CyberSA52016.2021.9478237",
                 "manual": "Download phishing_and_benign_websites.csv from https://zenodo.org/record/5807622 (a tab-separated copy also works) and import it:  python ml/download_datasets.py --import websites=PATH"},
    "emails": {"file": "phishing_email.csv", "license": "LGPL-3.0 as declared by the Hugging Face copy zefang-liu/phishing-email-dataset (original: Kaggle 'Phishing Email Detection' by Cyber Cop)",
               "manual": "Download Phishing_Email.csv from https://huggingface.co/datasets/zefang-liu/phishing-email-dataset and save it as data/raw/phishing_email.csv"},
}


MANUAL_ONLY = {"websites"}   # no stable direct-download URL: obtained manually, then --import


class DownloadError(Exception): pass


def http_get(url, headers=None, timeout=120):
    req = request.Request(url, headers={"User-Agent": "cybershield-ai-dataset-downloader", **(headers or {})})
    try:
        with request.urlopen(req, timeout=timeout) as r:
            buf, total = io.BytesIO(), 0
            while chunk := r.read(1 << 20):
                total += len(chunk)
                if total > MAX_BYTES: raise DownloadError(f"download exceeds {MAX_BYTES // 2**20} MB safety limit")
                buf.write(chunk)
            return buf.getvalue()
    except error.HTTPError as e:
        hint = {403: "access denied (PhishTank needs a descriptive User-Agent and ideally an app key)", 429: "rate limited, wait and retry", 509: "rate limited (PhishTank), wait and retry or use an app key",
                404: "file not found at this address"}.get(e.code, "HTTP error")
        raise DownloadError(f"HTTP {e.code}: {hint}") from e
    except error.URLError as e:
        raise DownloadError(f"network error: {e.reason}") from e
    except TimeoutError as e:
        raise DownloadError("timed out") from e


# ---------- validators: return (rows, note) or raise ValueError ----------
def validate_phishtank(path):
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        r = csv.DictReader(f); need = {"phish_id", "url", "submission_time", "verified", "online", "target"}
        if not need <= set(r.fieldnames or []): raise ValueError(f"unexpected columns {r.fieldnames}")
        n = sum(1 for _ in r)
    if n < 1000: raise ValueError(f"only {n} rows (expected thousands)")
    return n, "columns OK"


def validate_tranco(path):
    n = 0
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0 and (len(row) != 2 or not row[0].strip().isdigit()): raise ValueError(f"first row should be 'rank,domain', got {row}")
            n += 1
    if n < 100_000: raise ValueError(f"only {n} rows (expected ~1,000,000)")
    return n, "rank,domain OK"


def validate_sms(path):
    ham = spam = 0
    for line in open(path, encoding="utf-8", errors="replace"):
        lab = line.split("\t", 1)[0]
        if lab == "ham": ham += 1
        elif lab == "spam": spam += 1
        elif line.strip(): raise ValueError("line without ham/spam label")
    if ham + spam < 5000: raise ValueError(f"only {ham + spam} messages (UCI collection has 5,574)")
    return ham + spam, f"ham={ham} spam={spam}"


def validate_emails(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        r = csv.DictReader(f)
        if not {"Email Text", "Email Type"} <= set(r.fieldnames or []): raise ValueError(f"unexpected columns {r.fieldnames}")
        n = sum(1 for _ in r)
    if n < 5000: raise ValueError(f"only {n} rows")
    return n, "columns OK"


def validate_websites(path):
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        head = f.readline(); delim = "\t" if "\t" in head else ","
        if [h.strip() for h in head.rstrip("\r\n").split(delim)] != ["URLs", "Label"]: raise ValueError(f"expected header 'URLs<TAB>Label', got {head.strip()[:60]!r}")
        ben = phi = 0
        for row in csv.reader(f, delimiter=delim):
            if len(row) != 2: continue
            if row[1].strip().lower() == "benign": ben += 1
            elif row[1].strip().lower() == "phishing": phi += 1
            else: raise ValueError(f"unexpected label {row[1]!r}")
    if ben < 2000 or phi < 2000: raise ValueError(f"too few rows (benign={ben}, phishing={phi})")
    return ben + phi, f"benign={ben} phishing={phi}"


VALIDATORS = {"websites": validate_websites, "phishtank": validate_phishtank, "tranco": validate_tranco, "sms": validate_sms, "emails": validate_emails}


# ---------- fetchers: return the raw bytes to store ----------
def fetch_phishtank():
    user, key = os.environ.get("PHISHTANK_USERNAME"), os.environ.get("PHISHTANK_APP_KEY")
    if not user: print("  ! PHISHTANK_USERNAME not set: using a generic User-Agent, PhishTank may rate-limit or refuse.")
    url = f"https://data.phishtank.com/data/{key}/online-valid.csv.gz" if key else "https://data.phishtank.com/data/online-valid.csv.gz"
    raw = http_get(url, {"User-Agent": f"phishtank/{user or 'cybershield-ai'}"})
    return gzip.decompress(raw), url.replace(key, "<APP_KEY>") if key else url


def fetch_tranco():
    url = "https://tranco-list.eu/top-1m.csv.zip"
    z = zipfile.ZipFile(io.BytesIO(http_get(url)))
    name = next((n for n in z.namelist() if n.endswith(".csv")), None)
    if not name or z.getinfo(name).file_size > MAX_BYTES * 2: raise DownloadError("unexpected zip layout")
    return z.read(name), url


def fetch_sms():
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    z = zipfile.ZipFile(io.BytesIO(http_get(url)))
    name = next((n for n in z.namelist() if n.lower().endswith("smsspamcollection")), None)
    if not name: raise DownloadError("SMSSpamCollection not found inside the zip")
    return z.read(name), url


def fetch_emails():
    url = "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/main/Phishing_Email.csv"
    return http_get(url, timeout=300), url


def fetch_websites(): raise DownloadError("manual-only dataset (no stable direct-download URL)")


FETCHERS = {"websites": fetch_websites, "phishtank": fetch_phishtank, "tranco": fetch_tranco, "sms": fetch_sms, "emails": fetch_emails}


def read_any(path, name):
    """Plain bytes of a file you downloaded yourself: .csv/.tsv as is, or inside .zip / .gz / .bz2. The original download is never modified."""
    p = Path(path)
    if not p.is_file(): raise DownloadError(f"file not found: {p}")
    low = p.name.lower()
    def limited(fobj):
        data = fobj.read(MAX_BYTES * 2 + 1)
        if len(data) > MAX_BYTES * 2: raise DownloadError("decompressed file exceeds the safety limit")
        return data
    if low.endswith(".gz"):
        with gzip.open(p) as f: return limited(f)
    if low.endswith(".bz2"):
        with bz2.open(p) as f: return limited(f)
    if low.endswith(".zip"):
        z = zipfile.ZipFile(p)
        members = [i for i in z.infolist() if not i.is_dir()]
        want = [i for i in members if (i.filename.lower().endswith("smsspamcollection") if name == "sms" else i.filename.lower().endswith(".csv"))]
        if not want: raise DownloadError(f"no suitable file inside the zip (found: {[i.filename for i in members][:5]})")
        pick = max(want, key=lambda i: i.file_size)
        if pick.file_size > MAX_BYTES * 2: raise DownloadError("file inside the zip exceeds the safety limit")
        return z.read(pick)
    return limited(open(p, "rb"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def update_manifest(raw_dir, name, path, source, rows, note):
    mp = raw_dir / "MANIFEST.json"
    m = json.loads(mp.read_text()) if mp.exists() else {}
    m[name] = {"file": path.name, "source": source, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sha256": sha256(path),
               "bytes": path.stat().st_size, "rows": rows, "validation": note, "license": SPECS[name]["license"]}
    tmp = mp.with_suffix(".tmp"); tmp.write_text(json.dumps(m, indent=2)); tmp.replace(mp)


def run(names, raw_dir=RAW, force=False, validate_only=False, fetchers=None):
    raw_dir.mkdir(parents=True, exist_ok=True); fetchers = fetchers or FETCHERS; status = {}
    for n in names:
        spec, target = SPECS[n], raw_dir / SPECS[n]["file"]; print(f"[{n}] {spec['file']}")
        try:
            if validate_only:
                if not target.exists(): raise DownloadError("file not present")
                rows, note = VALIDATORS[n](target); update_manifest(raw_dir, n, target, "manually placed", rows, note); print(f"  validated: {rows} rows ({note})"); status[n] = "ok"; continue
            if target.exists() and not force:
                print(f"  exists, skipped (use --force to replace; the old file will be archived)"); status[n] = "skipped"; continue
            data, source = fetchers[n]()
            tmp = raw_dir / (spec["file"] + ".part"); tmp.write_bytes(data)
            try: rows, note = VALIDATORS[n](tmp)
            except ValueError: tmp.unlink(missing_ok=True); raise
            if target.exists():   # --force: archive, never destroy the original
                (raw_dir / "archive").mkdir(exist_ok=True)
                shutil.move(str(target), str(raw_dir / "archive" / f"{target.name}.{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"))
            tmp.replace(target); update_manifest(raw_dir, n, target, source, rows, note); print(f"  downloaded + validated: {rows} rows ({note})"); status[n] = "ok"
        except (DownloadError, ValueError, zipfile.BadZipFile, gzip.BadGzipFile, OSError) as e:
            print(f"  FAILED: {e}\n  Manual alternative: {spec['manual']}\n  Then run:  python ml/download_datasets.py --validate-only --only {n}"); status[n] = "failed"
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(SPECS), default=[n for n in SPECS if n not in MANUAL_ONLY]); ap.add_argument("--force", action="store_true"); ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--raw-dir", default=str(RAW))
    ap.add_argument("--import", dest="imports", nargs="+", metavar="NAME=PATH", help="import files YOU downloaded (csv/tsv/.zip/.gz/.bz2), e.g. phishtank=C:\\Users\\me\\Downloads\\online-valid.csv.zip tranco=top-1m.csv.zip sms=smsspamcollection.zip emails=Phishing_Email.csv")
    a = ap.parse_args(argv)
    if a.imports:
        fetch, names = {}, []
        for item in a.imports:
            n, _, path = item.partition("=")
            if n not in SPECS or not path: sys.exit(f"bad --import '{item}': use NAME=PATH with NAME one of {list(SPECS)}")
            names.append(n); fetch[n] = (lambda n=n, path=path: (read_any(path, n), "manual import: " + Path(path).name))
        st = run(names, Path(a.raw_dir), a.force, False, fetch)
        print("\nSummary:", ", ".join(f"{k}={v}" for k, v in st.items())); return 1 if "failed" in st.values() else 0
    st = run(a.only, Path(a.raw_dir), a.force, a.validate_only)
    print("\nSummary:", ", ".join(f"{k}={v}" for k, v in st.items()))
    return 1 if "failed" in st.values() else 0


if __name__ == "__main__":
    sys.exit(main())
