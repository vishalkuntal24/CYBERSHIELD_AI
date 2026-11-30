# Dataset documentation

Everything below describes what the pipeline expects. **No dataset is bundled with this project**: you download the raw files yourself
(`python ml/download_datasets.py`), and `data/raw/MANIFEST.json` then records the exact source, retrieval time, SHA-256, row count and licence of what you got.
Row counts for PhishTank, Tranco (as retrieved) and the e-mail corpus are therefore **not stated here**: they change or are not verified. Read them from the manifest and from
`data/processed/*_stats.json`, which are written during preparation.

## 1. Sources

| Dataset | Used for | Source | Format | Labels | Licence / terms (as published) |
|---|---|---|---|---|---|
| **PhishTank** | phishing URLs | https://phishtank.org/developer_info.php (feed `online-valid.csv`) | CSV: `phish_id,url,phish_detail_url,submission_time,verified,verification_time,online,target` | all rows are community-verified, online phishes; we additionally require `verified == yes` | PhishTank terms of use apply; credit PhishTank. Requires a descriptive User-Agent (`phishtank/<username>`); an application key is recommended, without it only a few downloads per day are allowed. |
| **Tranco** | benign domain candidates | https://tranco-list.eu/ (`top-1m.csv.zip`) | CSV `rank,domain`, up to 1,000,000 | none (popularity ranking only) | Combines Cisco Umbrella, Majestic (CC BY 3.0), CrUX (CC BY-SA 4.0) and Cloudflare Radar (CC BY-NC 4.0): **includes a non-commercial component**. Cite Le Pochat et al., "Tranco", NDSS 2019. Note the list ID shown on the site. |
| **UCI SMS Spam Collection** | SMS ham/spam | https://archive.ics.uci.edu/dataset/228/sms+spam+collection | TSV: `label<TAB>text` | `ham` 4,827 / `spam` 747 (total 5,574) | CC BY 4.0. Cite Almeida & Hidalgo (2011), doi:10.24432/C5CC84. English; UK forum spam + Singapore (NUS) student messages. |
| **Phishing e-mail corpus** | e-mail safe/phishing | Hugging Face copy `zefang-liu/phishing-email-dataset` (`Phishing_Email.csv`, ~52 MB) of the Kaggle dataset "Phishing Email Detection" by Cyber Cop | CSV: `"",Email Text,Email Type` | `Safe Email` / `Phishing Email` | Declared LGPL-3.0 on the Hugging Face page; the page points to the Kaggle original for full terms. Check them before redistributing. |

## 2. Preprocessing

**URLs (`ml/prepare_datasets.py urls`)**
1. PhishTank: keep `verified == yes`; normalise (trim, add scheme if missing, lower-case scheme/host, drop fragments); drop URLs with whitespace/control characters, non-http(s) schemes, invalid hosts or >2048 chars; remove exact duplicates; cap at 3 URLs per registered domain so one campaign or compromised host cannot dominate.
2. Tranco: validate domains (syntax, no IPs); remove any registered domain that appears in the verified PhishTank data; one row per registered domain; sample equally from 6 log-rank bands (so obscure legitimate domains are included, not only the top of the list), topping up shortfalls uniformly; balance to 1:1 with phishing (`--ratio`).
3. Output `data/processed/real_urls.csv` + `real_urls_stats.json` (counts after every stage, seed, raw-file hashes). Raw files are only read.

**Messages (`ml/prepare_datasets.py messages`)**: parse each corpus separately into `text,label,source,original_label`; drop empty/invalid rows; apply `ml/text_preprocess.py` (HTML stripped, lower-case, URLs/e-mail addresses/phone numbers masked, digits, currency symbols and `!` kept); remove exact **and near-duplicates** (numbers collapsed) to limit train/test leakage from templated spam. Only the *preprocessed* text is stored, so personal data in the raw messages is not copied into processed files.

## 3. Why the URL model looks only at the host
Tranco gives **domains, not URLs**, while PhishTank gives full URLs with paths. Training on both as they are would let the model learn "has a path/long URL = phishing" and score legitimate deep links (`github.com/user/repo/issues/42`) as phishing. By default (`--mode host`) both training and inference therefore show the model only `http://<host>/` (scheme, port, path and query dropped). Path-level signals (`.apk` links, piracy keywords, sensitive words in the path) are still checked by the rule indicators and safety floors on the **full** URL. `--mode full` exists for comparison but its metrics are inflated by this artefact.


## 6. Mowar & Jain "Phishing and Benign Websites" dataset (supplied by the project owner)
- **Source:** P. Mowar and M. Jain, "Fishing out the Phishing Websites", CyberSA 2021, doi:10.1109/CyberSA52016.2021.9478237; data on Zenodo, record 5807622 (Delhi Technological University), listed as open access. Check the exact licence on the Zenodo page. The original file is `phishing_and_benign_websites.csv` (3.2 MB); the supplied copy is the same data as tab-separated text.
- **Content:** 38,800 labelled URLs, columns `URLs`, `Label` (`Benign` / `Phishing`), exactly 19,400 per class. Imported with `python ml/download_datasets.py --import websites=PATH` (manual-only: no stable direct-download URL), prepared with `python ml/prepare_datasets.py urls --source websites`.
- **Cleaning result on the supplied file:** 51 invalid URLs removed, 4,281 duplicate URLs removed, no conflicting labels, capped at 3 URLs per registered domain per class (17,456 removed: Wikipedia alone had 1,567 benign URLs, sanca.fr 916 phishing URLs from one campaign), then the larger class was down-sampled: **16,066 URLs = 8,033 phishing + 8,033 benign from 12,272 registered domains**.
- **Artefacts found by inspecting the raw file (and how they are handled):**
  - *Every* URL starts with `www.`, even `www.en.wikipedia.org`. Stripped in the model view.
  - Benign URLs are essentially all `http` (1 of 19,400 is https) while 43% of phishing URLs are `https`. A model would learn "https = phishing", which is false today. The scheme is neutralised in the model view; the "No HTTPS" rule still looks at the real URL.
  - Benign and phishing URLs come from different periods (benign looks ~2009-2010: obscure long-tail sites; phishing includes OneDrive/SharePoint-era lures). A **temporal and popularity confound** remains and cannot be removed: the model partly learns "old obscure site vs newer site".
  - Phishing is concentrated on shared platforms (blogspot.com, appspot.com, sharepoint.com, google.com) and benign on a few big sites; hence the per-domain cap and the domain-disjoint split.
- **Why this file is still useful:** both classes contain realistic paths and queries, so the "bare-domain vs full-URL" bias of the PhishTank+Tranco pairing (section 3) does not arise, and the model can use path information (`--mode auto` selects the full view).

## 4. Known limitations (read before quoting any number)
- Benign label = "popular Tranco domain not seen in verified PhishTank". It is a defensible heuristic, **not proof of safety**; no reputation service was consulted.
- Benign samples skew popular/well-known; lesser-known legitimate sites will be flagged more often than the test metrics suggest.
- PhishTank entries are phishes that were online when downloaded; the data drift quickly. Phishing hosted on legitimate platforms (e.g. free-hosting subdomains) is hard to separate by host alone.
- Training is class-balanced; in real traffic almost everything is benign, so real-world precision is lower than test precision.
- "Registered domain" is approximated without the Public Suffix List.
- SMS data: English, ~2002-2011, UK/Singapore. E-mail corpus: older English text; the page of the Hugging Face copy shows rows labelled "Phishing Email" that read like generic spam, so the positive class is a **spam/phishing mix**. The task is therefore binary HAM vs SPAM/PHISHING and does not distinguish spam from fraud.
- Modern Indian/Hinglish scams, UPI/KYC lures, WhatsApp-style text and non-English messages are poorly represented. The rule-based layer exists to help there.
- The two message corpora differ strongly in length and style; the training report includes cross-source transfer scores to show this gap.
- PhishTank changes every hour, so an identical rerun needs the same raw file (archive it; the SHA-256 is in the manifest). Tranco lists are citable by ID.

## 5. Ethics and safety
URLs are handled purely as strings: nothing is ever requested, opened or executed during download, preparation or training. Treat all dataset content as untrusted. Do not commit `data/raw/`, API keys or credentials (keys are read from environment variables only). Keep the required attribution when presenting results.
