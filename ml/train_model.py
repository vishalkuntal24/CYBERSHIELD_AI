"""Train the URL phishing classifier (Random Forest) on the REAL processed dataset (PhishTank + Tranco).
Refuses to run if the real data is missing or too small. It NEVER falls back to synthetic data.

  python ml/train_model.py                      # default: host-level view
  python ml/train_model.py --mode full          # full-URL view (see DATASET_DOCUMENTATION.md for why it is biased)
"""
import argparse, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

import joblib, numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml.feature_extraction import FEATURE_NAMES, features_for_model, model_view


def metrics_at(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": round(float(t), 3), "accuracy": round(accuracy_score(y, pred), 4), "precision": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred, zero_division=0), 4), "f1": round(f1_score(y, pred, zero_division=0), 4),
            "false_positive_rate": round(fp / max(1, fp + tn), 4), "false_negative_rate": round(fn / max(1, fn + tp), 4),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def make_rf(a, seed): return RandomForestClassifier(n_estimators=a.trees, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "processed" / "real_urls.csv"))
    ap.add_argument("--model-dir", default=str(ROOT / "ml" / "models"))
    ap.add_argument("--mode", choices=["auto", "host", "full"], default="auto", help="auto: host view if benign data are bare Tranco domains, full view if benign URLs have realistic paths")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--recall-target", type=float, default=0.95, help="threshold is tuned on out-of-fold TRAIN predictions to reach this phishing recall")
    ap.add_argument("--min-per-class", type=int, default=1000, help="refuse to train with fewer real samples per class")
    a = ap.parse_args(argv)

    data = Path(a.data)
    if not data.exists():
        print(f"ERROR: {data} not found.\nThe real dataset has not been prepared. Run:\n  python ml/download_datasets.py\n  python ml/prepare_datasets.py urls\n"
              "This script will not generate synthetic data to replace it.", file=sys.stderr); return 2
    df = pd.read_csv(data)
    counts = df.label.value_counts().to_dict()
    if min(counts.get(0, 0), counts.get(1, 0)) < a.min_per_class:
        print(f"ERROR: dataset too small to train responsibly: legitimate={counts.get(0, 0)}, phishing={counts.get(1, 0)} (need >= {a.min_per_class} each).", file=sys.stderr); return 3

    srcs = sorted(df.source.unique())
    if a.mode == "auto": a.mode = "host" if "tranco" in set(df[df.label == 0].source) else "full"
    print(f"Data sources: {srcs}; model input view: {a.mode}")
    df["view"] = [model_view(u, a.mode) for u in df.url]
    before = len(df)
    conflict = df.groupby("view").label.nunique(); conflict = set(conflict[conflict > 1].index)
    df = df[~df.view.isin(conflict)].drop_duplicates(subset=["view", "label"]).reset_index(drop=True)   # conflicting labels / identical model inputs removed
    removed_dupes = before - len(df)
    X = pd.DataFrame([features_for_model(u, a.mode) for u in df.url])[FEATURE_NAMES]
    y, groups = df.label.to_numpy(), df.registered_domain.to_numpy()

    # ---- held-out TEST split: grouped by registered domain so one campaign/domain is never on both sides ----
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed)
    tr, te = next(outer.split(X, y, groups))
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
    leak = {"shared_registered_domains": len(set(groups[tr]) & set(groups[te])), "shared_model_inputs": len(set(df.view.iloc[tr]) & set(df.view.iloc[te]))}
    assert leak["shared_registered_domains"] == 0 and leak["shared_model_inputs"] == 0, leak

    # ---- grouped cross-validation on TRAIN only: stability estimate + threshold tuning (the test set is never used for tuning) ----
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=a.seed)
    oof = np.zeros(len(tr)); folds = []
    for i, (a_idx, b_idx) in enumerate(inner.split(Xtr, ytr, groups[tr])):
        m = make_rf(a, a.seed + i).fit(Xtr.iloc[a_idx], ytr[a_idx]); p = m.predict_proba(Xtr.iloc[b_idx])[:, 1]; oof[b_idx] = p
        folds.append({"roc_auc": roc_auc_score(ytr[b_idx], p), **{k: v for k, v in metrics_at(ytr[b_idx], p, 0.5).items() if k in ("precision", "recall", "f1")}})
    cv = {k: {"mean": round(float(np.mean([f[k] for f in folds])), 4), "std": round(float(np.std([f[k] for f in folds])), 4)} for k in ("roc_auc", "precision", "recall", "f1")}
    ok = [t for t in np.arange(0.05, 0.96, 0.01) if recall_score(ytr, oof >= t) >= a.recall_target]
    tuned = float(max(ok)) if ok else 0.5   # highest threshold that still reaches the recall target = fewest false alarms
    tuned_note = f"highest out-of-fold threshold with phishing recall >= {a.recall_target}" if ok else f"recall target {a.recall_target} not reachable; using 0.5"

    # ---- final model on the full training split, evaluated ONCE on the untouched test split ----
    clf = make_rf(a, a.seed).fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    res = {"at_0.5": metrics_at(yte, p, 0.5), "at_tuned_threshold": metrics_at(yte, p, tuned),
           "roc_auc": round(roc_auc_score(yte, p), 4), "pr_auc": round(average_precision_score(yte, p), 4),
           "threshold_table": [metrics_at(yte, p, t) for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]}
    stats_path = data.with_name("real_urls_stats.json")
    prep = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    names = {"phishtank": "PhishTank verified phishing", "tranco": "Tranco popular domains", "websites_tsv": "Mowar & Jain 2021 Phishing and Benign Websites (Zenodo 5807622)"}
    from sklearn.metrics import roc_auc_score as _auc
    single = sorted(((f, max(_auc(yte, Xte[f]), 1 - _auc(yte, Xte[f]))) for f in FEATURE_NAMES if Xte[f].nunique() > 1), key=lambda x: -x[1])[:5]
    meta = {"data_source": "REAL (" + " + ".join(names.get(x, x) for x in srcs) + ")", "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "algorithm": f"RandomForestClassifier(n_estimators={a.trees}, min_samples_leaf=2, class_weight=balanced_subsample)", "seed": a.seed,
            "representation": a.mode, "sklearn_version": sklearn.__version__, "features": FEATURE_NAMES, "dataset_file": str(data.name),
            "dataset_sha256": hashlib.sha256(data.read_bytes()).hexdigest(), "preparation": prep,
            "dataset": {"total": int(len(df)), "legitimate": int((y == 0).sum()), "phishing": int((y == 1).sum()), "removed_conflicting_or_duplicate_inputs": int(removed_dupes),
                        "train": int(len(tr)), "test": int(len(te)), "train_phishing": int(ytr.sum()), "test_phishing": int(yte.sum())},
            "leakage_checks": leak, "split": "StratifiedGroupKFold(5) fold 0 as test; groups = registered domain", "cross_validation_on_train": cv, "single_feature_roc_auc_top5": {k: round(float(v), 3) for k, v in single},
            "recommended_threshold": round(tuned, 3), "threshold_note": tuned_note}
    top = sorted(zip(FEATURE_NAMES, clf.feature_importances_), key=lambda x: -x[1])[:10]
    extra = []
    if "websites_tsv" in srcs: extra = ["Benign and phishing URLs in the Mowar & Jain file come from different periods/crawls (benign looks ~2009-2010, phishing is newer): the model may partly learn era-specific patterns. Scheme and leading 'www.' are neutralised, but this confound cannot be removed.",
                                       "Classes were balanced by down-sampling and capped per registered domain, so a few very large sites (e.g. Wikipedia, blogspot) are under-represented relative to their real traffic share."]
    out = {**meta, "test_metrics": res, "feature_importance": {k: round(float(v), 4) for k, v in top},
           "limitations": extra + ["Test-set metrics do not guarantee real-world performance.", "If Tranco is the benign source: benign samples are popular domains (Tranco); lesser-known legitimate sites are under-represented, so false alarms on them are likely higher than reported.",
                           "Phishing samples are verified, online-at-download-time PhishTank entries; newer or targeted campaigns may differ.",
                           "Classes are balanced for training; real traffic is overwhelmingly benign, so precision in practice will be lower than reported.",
                           "Registered domain is approximated without the Public Suffix List."]}
    md = Path(a.model_dir); md.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "features": FEATURE_NAMES, "mode": a.mode, "threshold": tuned, "meta": meta}, md / "url_rf.joblib")
    (md / "url_metrics.json").write_text(json.dumps(out, indent=2))
    r5 = res["at_0.5"]; rt = res["at_tuned_threshold"]
    print(f"\nTrained on {len(tr)} / tested on {len(te)} (domain-disjoint). mode={a.mode}\n"
          f"  @0.50  precision {r5['precision']:.3f}  recall {r5['recall']:.3f}  F1 {r5['f1']:.3f}  FPR {r5['false_positive_rate']:.3f}  FNR {r5['false_negative_rate']:.3f}  confusion {r5['confusion_matrix']}\n"
          f"  @{tuned:.2f}  precision {rt['precision']:.3f}  recall {rt['recall']:.3f}  F1 {rt['f1']:.3f}  FPR {rt['false_positive_rate']:.3f}  FNR {rt['false_negative_rate']:.3f}\n"
          f"  ROC-AUC {res['roc_auc']}  PR-AUC {res['pr_auc']}   (5x-fold grouped CV on train: F1 {cv['f1']['mean']}+/-{cv['f1']['std']})\n"
          "Trade-off: lowering the threshold catches more phishing (fewer false negatives) but flags more legitimate sites (more false alarms).\n"
          "These are test-set numbers on this dataset only; they do not guarantee real-world performance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
