"""Turn RAW datasets into clean processed files (raw files are only read, never modified).

  python ml/prepare_datasets.py urls       # data/processed/real_urls.csv (+ _stats.json)
  python ml/prepare_datasets.py messages   # data/processed/real_messages.csv (+ _stats.json)
  python ml/prepare_datasets.py all

URLs are treated purely as strings: nothing is ever fetched or opened.
Benign label basis: a Tranco-ranked domain that does NOT appear in the verified PhishTank data. This is a defensible heuristic, not proof of safety."""
import argparse, csv, json, math, random, re, sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml.feature_extraction import _registered_domain
from ml.text_preprocess import preprocess, near_key, TAG_RE
csv.field_size_limit(2 ** 31 - 1)
HOST_RE = re.compile(r"^(?=.{1,253}$)([a-z0-9_]([a-z0-9_-]{0,61}[a-z0-9_])?\.)+[a-z0-9-]{2,63}$")
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def need(path, hint):
    if not Path(path).exists(): sys.exit(f"ERROR: missing raw file {path}\n{hint}\nRun: python ml/download_datasets.py   (nothing synthetic will be substituted)")


def normalize_url(u):
    """Returns a normalised URL string or None. Pure string handling, never touches the network."""
    u = (u or "").strip()
    if not u or len(u) > 2048 or re.search(r"[\s\x00-\x1f]", u): return None
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u): u = "http://" + u
    try: p = urlparse(u)
    except ValueError: return None
    if p.scheme.lower() not in ("http", "https"): return None
    host = (p.hostname or "").lower().rstrip(".")
    if not host or not (HOST_RE.match(host) or IP_RE.match(host)): return None
    port = f":{p.port}" if p.port and p.port not in (80, 443) else ""
    return f"{p.scheme.lower()}://{host}{port}{p.path or '/'}" + (f"?{p.query}" if p.query else "")


def prepare_urls(raw_dir, out_dir, seed=42, max_per_domain=3, ratio=1.0, min_phish=1000, tranco_max_rank=1_000_000):
    pt, tr = Path(raw_dir) / "phishtank.csv", Path(raw_dir) / "tranco.csv"
    need(pt, "PhishTank verified-phishing CSV is required."); need(tr, "Tranco ranking CSV is required.")
    rnd, st = random.Random(seed), {"stage_counts": {}}
    # ---- phishing (PhishTank): verified only ----
    ph = pd.read_csv(pt, dtype=str, keep_default_na=False, encoding_errors="replace")
    st["stage_counts"]["phishtank_raw_rows"] = len(ph)
    ph = ph[ph["verified"].str.lower() == "yes"]; st["stage_counts"]["phishtank_verified"] = len(ph)
    ph = ph.assign(url=[normalize_url(u) for u in ph["url"]]); bad = ph.url.isna().sum(); ph = ph.dropna(subset=["url"])
    st["stage_counts"]["phishtank_invalid_urls_removed"] = int(bad)
    n0 = len(ph); ph = ph.drop_duplicates(subset="url"); st["stage_counts"]["phishtank_duplicate_urls_removed"] = n0 - len(ph)
    ph = ph.assign(registered_domain=[_registered_domain(urlparse(u).hostname or "") for u in ph.url])
    n0 = len(ph)
    ph = ph.sample(frac=1, random_state=seed).groupby("registered_domain").head(max_per_domain)   # seeded shuffle, then keep at most N per registered domain
    st["stage_counts"]["phishtank_removed_by_per_domain_cap"] = n0 - len(ph); st["per_domain_cap"] = max_per_domain
    if len(ph) < min_phish: sys.exit(f"ERROR: only {len(ph)} usable verified phishing URLs after cleaning (need >= {min_phish}). Refusing to continue; no synthetic data is generated.")
    phish_domains = set(ph.registered_domain)
    # ---- benign candidates (Tranco): validated + filtered ----
    tdf = pd.read_csv(tr, header=None, names=["rank", "domain"], dtype={"rank": int, "domain": str}, encoding_errors="replace")
    st["stage_counts"]["tranco_raw_rows"] = len(tdf)
    tdf = tdf[tdf["rank"] <= tranco_max_rank]; tdf = tdf.assign(domain=tdf.domain.str.strip().str.lower().str.rstrip("."))
    ok = tdf.domain.map(lambda d: bool(HOST_RE.match(d)) and not IP_RE.match(d)); st["stage_counts"]["tranco_invalid_domains_removed"] = int((~ok).sum()); tdf = tdf[ok]
    tdf = tdf.assign(registered_domain=[_registered_domain(d) for d in tdf.domain])
    n0 = len(tdf); tdf = tdf[~tdf.registered_domain.isin(phish_domains)]; st["stage_counts"]["tranco_removed_seen_in_phishtank"] = n0 - len(tdf)
    n0 = len(tdf); tdf = tdf.drop_duplicates(subset="registered_domain"); st["stage_counts"]["tranco_duplicate_registered_domains_removed"] = n0 - len(tdf)
    # balance + diversity: equal numbers from log-rank bands so obscure legitimate domains are represented, not just the very top
    n_ben = min(len(tdf), int(len(ph) * ratio)); bands = 6
    tdf = tdf.assign(band=pd.cut(tdf["rank"].map(math.log10), bins=bands, labels=False, include_lowest=True))
    per = max(1, n_ben // bands); parts = [g.sample(min(len(g), per), random_state=seed) for _, g in tdf.groupby("band")]
    ben = pd.concat(parts)
    short = n_ben - len(ben)   # top rank bands hold few domains, so top up the shortfall uniformly from the rest of the pool (seeded)
    if short > 0:
        rest = tdf.drop(ben.index); ben = pd.concat([ben, rest.sample(min(short, len(rest)), random_state=seed)])
    st["stage_counts"]["tranco_sampled_per_band"] = {int(k): int(v) for k, v in ben.band.value_counts().sort_index().items()}
    ben = ben.assign(url=["http://" + d + "/" for d in ben.domain])
    out = pd.concat([ph.assign(label=1, source="phishtank", rank="")[["url", "label", "source", "registered_domain", "rank", "submission_time", "target"]],
                     ben.assign(label=0, source="tranco", submission_time="", target="")[["url", "label", "source", "registered_domain", "rank", "submission_time", "target"]]])
    out = out.sample(frac=1, random_state=seed).reset_index(drop=True)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); out.to_csv(out_dir / "real_urls.csv", index=False)
    st.update({"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": seed, "balance_ratio_benign_to_phish": ratio,
               "final": {"total": len(out), "phishing": int((out.label == 1).sum()), "legitimate": int((out.label == 0).sum()), "by_source": out.source.value_counts().to_dict(),
                         "phishing_unique_registered_domains": int(ph.registered_domain.nunique())},
               "tranco_rank_bands_sampled": bands, "raw_manifest": json.loads((Path(raw_dir) / "MANIFEST.json").read_text()) if (Path(raw_dir) / "MANIFEST.json").exists() else "no manifest",
               "notes": ["Benign label = ranked in Tranco and not present in verified PhishTank data. Not verified against any reputation service.", "Registered domain approximated without the Public Suffix List."]})
    (out_dir / "real_urls_stats.json").write_text(json.dumps(st, indent=2)); print(json.dumps(st["final"], indent=2)); return st


def canon_key(url):
    """Identity of a URL for de-duplication: scheme, leading www and trailing slash do not make a URL 'different'."""
    u = re.sub(r"^[a-z]+://", "", url.lower()); u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")


def prepare_urls_websites(raw_dir, out_dir, seed=42, max_per_domain=3, min_phish=1000):
    """Mowar & Jain (2021) 'Phishing and Benign Websites' dataset: labelled URLs (Benign/Phishing) WITH paths for both classes."""
    f = Path(raw_dir) / "phishing_and_benign_websites.tsv"
    need(f, "The Phishing and Benign Websites file is required (https://zenodo.org/record/5807622). Use: python ml/download_datasets.py --import websites=PATH")
    with open(f, encoding="utf-8-sig", errors="replace") as fh: delim = "\t" if "\t" in fh.readline() else ","
    df = pd.read_csv(f, sep=delim, dtype=str, keep_default_na=False, encoding="utf-8-sig", encoding_errors="replace")
    st = {"source_file": f.name, "stage_counts": {"raw_rows": len(df)}}
    df["label"] = df["Label"].str.strip().str.lower().map({"benign": 0, "phishing": 1})
    st["stage_counts"]["bad_labels_removed"] = int(df.label.isna().sum()); df = df.dropna(subset=["label"]).astype({"label": int})
    df["url"] = [normalize_url(u) for u in df["URLs"]]
    st["stage_counts"]["invalid_urls_removed"] = int(df.url.isna().sum()); df = df.dropna(subset=["url"])
    df["key"] = df.url.map(canon_key)
    conflict = df.groupby("key").label.nunique(); conflict = set(conflict[conflict > 1].index)
    st["stage_counts"]["conflicting_label_urls_removed"] = int(df.key.isin(conflict).sum()); df = df[~df.key.isin(conflict)]
    n0 = len(df); df = df.drop_duplicates(subset=["key", "label"]); st["stage_counts"]["duplicate_urls_removed"] = n0 - len(df)
    df["registered_domain"] = [_registered_domain(urlparse(u).hostname or "") for u in df.url]
    n0 = len(df)
    df = df.sample(frac=1, random_state=seed).groupby(["label", "registered_domain"]).head(max_per_domain)   # cap per class+domain (seeded)
    st["stage_counts"]["removed_by_per_domain_cap"] = n0 - len(df); st["per_domain_cap"] = max_per_domain
    n_min = int(df.label.value_counts().min())
    if n_min < min_phish: sys.exit(f"ERROR: only {n_min} URLs in the smaller class after cleaning (need >= {min_phish}). No synthetic data is generated.")
    st["stage_counts"]["majority_class_downsampled_by"] = int(len(df) - 2 * n_min)
    df = pd.concat([g.sample(n_min, random_state=seed) for _, g in df.groupby("label")]).sample(frac=1, random_state=seed)
    out = df.assign(source="websites_tsv", rank="", submission_time="", target="")[["url", "label", "source", "registered_domain", "rank", "submission_time", "target"]].reset_index(drop=True)
    u = out.assign(https=out.url.str.startswith("https://"), query=out.url.str.contains(r"\?"), length=out.url.str.len()).groupby("label")
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); out.to_csv(out_dir / "real_urls.csv", index=False)
    st.update({"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": seed,
               "final": {"total": len(out), "phishing": int((out.label == 1).sum()), "legitimate": int((out.label == 0).sum()), "by_source": {"websites_tsv": len(out)},
                         "unique_registered_domains": int(out.registered_domain.nunique())},
               "class_differences_after_cleaning": {"https_share": u.https.mean().round(3).rename({0: "benign", 1: "phishing"}).to_dict(), "query_share": u["query"].mean().round(3).rename({0: "benign", 1: "phishing"}).to_dict(),
                                                    "avg_length": u.length.mean().round(1).rename({0: "benign", 1: "phishing"}).to_dict()},
               "raw_sha256": __import__("hashlib").sha256(f.read_bytes()).hexdigest(),
               "provenance": "Mowar & Jain (2021), 'Phishing and Benign Websites Dataset', Zenodo record 5807622; paper doi:10.1109/CyberSA52016.2021.9478237. File supplied by the project owner.",
               "notes": ["Every URL in the raw file is prefixed with 'www.' (even en.wikipedia.org); the model view strips it.", "Raw benign URLs are ~100% http while ~43% of phishing URLs are https: scheme is neutralised in the model view so it cannot act as a shortcut.",
                         "Benign and phishing URLs come from different periods/crawls (benign looks ~2009-2010); a temporal confound cannot be removed.", "Registered domain approximated without the Public Suffix List."]})
    (out_dir / "real_urls_stats.json").write_text(json.dumps(st, indent=2)); print(json.dumps({**st["final"], **{"cleaning": st["stage_counts"]}}, indent=2)); return st


def prepare_messages(raw_dir, out_dir, seed=42, max_chars=5000):
    sms, em = Path(raw_dir) / "sms_spam_collection.tsv", Path(raw_dir) / "phishing_email.csv"
    need(sms, "UCI SMS Spam Collection is required."); rows, st = [], {"dropped": {}}
    def drop(k): st["dropped"][k] = st["dropped"].get(k, 0) + 1
    for line in open(sms, encoding="utf-8", errors="replace"):
        if not line.strip(): continue
        lab, _, txt = line.rstrip("\n").partition("\t")
        if lab not in ("ham", "spam"): drop("sms_bad_label"); continue
        rows.append(("uci_sms", lab, 1 if lab == "spam" else 0, txt))
    if em.exists():
        with open(em, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                lab, txt = (r.get("Email Type") or "").strip(), r.get("Email Text") or ""
                if lab not in ("Safe Email", "Phishing Email"): drop("email_bad_label"); continue
                if not txt.strip() or txt.strip().lower() == "empty": drop("email_empty"); continue
                rows.append(("phishing_email", lab, 1 if lab == "Phishing Email" else 0, txt[:max_chars * 2]))
    else: print("WARNING: phishing_email.csv missing: preparing SMS only (run download_datasets.py for the email corpus)."); st["email_dataset"] = "missing"
    seen, out = set(), []
    for src, orig, y, txt in rows:
        clean = preprocess(txt)
        if len(clean) < 5: drop("too_short_after_cleaning"); continue
        k = near_key(clean)
        if k in seen: drop("duplicate_or_near_duplicate"); continue   # also removes train/test leakage from templated spam
        seen.add(k); out.append({"text": clean, "label": y, "source": src, "original_label": orig, "chars": len(clean)})
    df = pd.DataFrame(out).sample(frac=1, random_state=seed).reset_index(drop=True)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); df.to_csv(out_dir / "real_messages.csv", index=False)
    st.update({"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "preprocess_version": __import__("ml.text_preprocess", fromlist=["VERSION"]).VERSION,
               "raw_rows_read": len(rows), "final": {"total": len(df), "by_source_label": {f"{a}/{b}": int(n) for (a, b), n in df.groupby(["source", "original_label"]).size().items()},
                                                   "avg_chars": df.groupby("source").chars.mean().round(1).to_dict()},
               "notes": ["Stored text is the PREPROCESSED form only (URLs, e-mail addresses, phone numbers masked); raw message bodies are not copied.", "SMS = short, UK/Singapore, collected ~2002-2011; e-mails = long, English, older corpora. Different registers."]})
    (out_dir / "real_messages_stats.json").write_text(json.dumps(st, indent=2)); print(json.dumps(st["final"], indent=2)); return st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["urls", "messages", "all"]); ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw")); ap.add_argument("--out-dir", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--max-per-domain", type=int, default=3); ap.add_argument("--ratio", type=float, default=1.0)
    ap.add_argument("--min-phish", type=int, default=1000)
    ap.add_argument("--source", choices=["auto", "phishtank_tranco", "websites"], default="auto", help="URL data: PhishTank+Tranco or the Mowar & Jain websites file (auto: PhishTank+Tranco if both exist, else websites)")
    a = ap.parse_args(argv)
    if a.what in ("urls", "all"):
        raw = Path(a.raw_dir); src = a.source
        if src == "auto": src = "phishtank_tranco" if (raw / "phishtank.csv").exists() and (raw / "tranco.csv").exists() else "websites"
        print(f"URL source: {src}")
        if src == "websites": prepare_urls_websites(a.raw_dir, a.out_dir, a.seed, a.max_per_domain, a.min_phish)
        else: prepare_urls(a.raw_dir, a.out_dir, a.seed, a.max_per_domain, a.ratio, a.min_phish)
    if a.what in ("messages", "all"): prepare_messages(a.raw_dir, a.out_dir, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
