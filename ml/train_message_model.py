"""Train the message classifier (TF-IDF + Multinomial Naive Bayes vs Logistic Regression) on REAL data
(UCI SMS Spam Collection + public phishing-email corpus). Refuses to run without the real processed data; never uses synthetic text.

  python ml/train_message_model.py
Model selection uses cross-validation on the TRAIN split only (PR-AUC). The test split is evaluated once, after selection."""
import argparse, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

import joblib, numpy as np, pandas as pd, sklearn
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml.text_preprocess import TOKEN_PATTERN, VERSION


def vec(): return TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True, lowercase=False)   # text is already lower-cased by preprocess()


def m_at(y, p, t=0.5):
    pr = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return {"accuracy": round(accuracy_score(y, pr), 4), "precision": round(precision_score(y, pr, zero_division=0), 4), "recall": round(recall_score(y, pr, zero_division=0), 4),
            "f1": round(f1_score(y, pr, zero_division=0), 4), "false_positive_rate": round(fp / max(1, fp + tn), 4), "false_negative_rate": round(fn / max(1, fn + tp), 4),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]], "n": int(len(y))}


def full(y, p, t): return {**m_at(y, p, t), "roc_auc": round(roc_auc_score(y, p), 4) if len(set(y)) > 1 else None, "pr_auc": round(average_precision_score(y, p), 4) if len(set(y)) > 1 else None}


def candidates(seed):
    c = {}
    for a in (0.05, 0.1, 0.3, 1.0): c[f"MultinomialNB(alpha={a})"] = ("naive_bayes", MultinomialNB(alpha=a))
    for C in (1, 4, 16): c[f"LogisticRegression(C={C})"] = ("logistic_regression", LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=seed))
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "processed" / "real_messages.csv")); ap.add_argument("--model-dir", default=str(ROOT / "ml" / "models"))
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--test-size", type=float, default=0.2); ap.add_argument("--recall-target", type=float, default=0.95)
    ap.add_argument("--min-per-class", type=int, default=500); a = ap.parse_args(argv)
    d = Path(a.data)
    if not d.exists():
        print(f"ERROR: {d} not found.\nRun:\n  python ml/download_datasets.py\n  python ml/prepare_datasets.py messages\nNo synthetic text will be generated as a substitute.", file=sys.stderr); return 2
    df = pd.read_csv(d, keep_default_na=False); df = df[df.text.str.len() > 0]; cnt = df.label.value_counts().to_dict()
    if min(cnt.get(0, 0), cnt.get(1, 0)) < a.min_per_class:
        print(f"ERROR: too few real messages: ham={cnt.get(0, 0)}, spam/phishing={cnt.get(1, 0)} (need >= {a.min_per_class} each).", file=sys.stderr); return 3
    strat = df.source + "/" + df.label.astype(str)
    tr_i, te_i = train_test_split(np.arange(len(df)), test_size=a.test_size, stratify=strat, random_state=a.seed)
    Xtr, ytr, Xte, yte = df.text.iloc[tr_i], df.label.iloc[tr_i].to_numpy(), df.text.iloc[te_i], df.label.iloc[te_i].to_numpy()
    assert not (set(Xtr) & set(Xte)), "identical texts across train/test"

    # ---- model selection: stratified 5-fold CV on TRAIN only, metric = PR-AUC (spam is the minority class) ----
    cv = StratifiedKFold(5, shuffle=True, random_state=a.seed); table = {}
    for name, (fam, clf) in candidates(a.seed).items():
        p = cross_val_predict(Pipeline([("v", vec()), ("c", clone(clf))]), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        table[name] = {"family": fam, "cv_pr_auc": round(average_precision_score(ytr, p), 4), "cv_f1": round(f1_score(ytr, p >= 0.5), 4), "cv_recall": round(recall_score(ytr, p >= 0.5), 4), "_oof": p}
    best_per_family = {}
    for n, r in table.items():
        if r["family"] not in best_per_family or r["cv_pr_auc"] > table[best_per_family[r["family"]]]["cv_pr_auc"]: best_per_family[r["family"]] = n
    chosen = max(best_per_family.values(), key=lambda n: (table[n]["cv_pr_auc"], table[n]["cv_recall"]))
    fam, base = candidates(a.seed)[chosen]
    # decision threshold tuned on out-of-fold TRAIN predictions to protect spam recall (clamped to [0.2, 0.5])
    oof = table[chosen]["_oof"]; ok = [t for t in np.arange(0.2, 0.51, 0.01) if recall_score(ytr, oof >= t) >= a.recall_target]
    thr = float(max(ok)) if ok else (0.5 if recall_score(ytr, oof >= 0.5) >= a.recall_target else 0.2)

    def fit(X, y, clf):
        v = vec().fit(X); return v, clone(clf).fit(v.transform(X), y)
    finalists = {}
    for family, name in best_per_family.items():   # both finalists evaluated ONCE on the test split, for transparency; selection used CV only
        v, c = fit(Xtr, ytr, candidates(a.seed)[name][1]); finalists[name] = full(yte, c.predict_proba(v.transform(Xte))[:, 1], 0.5)
    vz, clf = fit(Xtr, ytr, base); pte = clf.predict_proba(vz.transform(Xte))[:, 1]
    res = {"at_0.5": full(yte, pte, 0.5), "at_tuned_threshold": full(yte, pte, thr)}
    per_source = {s: full(yte[(df.source.iloc[te_i] == s).to_numpy()], pte[(df.source.iloc[te_i] == s).to_numpy()], thr) for s in df.source.unique() if len(set(yte[(df.source.iloc[te_i] == s).to_numpy()])) > 1}
    transfer = {}
    srcs = list(df.source.unique())
    if len(srcs) == 2:   # cross-source generalisation: train on one corpus, test on the other's test part
        for s_tr, s_te in (srcs, srcs[::-1]):
            m_tr, m_te = (df.source.iloc[tr_i] == s_tr).to_numpy(), (df.source.iloc[te_i] == s_te).to_numpy()
            if len(set(ytr[m_tr])) > 1 and len(set(yte[m_te])) > 1:
                v2, c2 = fit(Xtr[m_tr], ytr[m_tr], base); transfer[f"train_{s_tr}__test_{s_te}"] = full(yte[m_te], c2.predict_proba(v2.transform(Xte[m_te]))[:, 1], 0.5)
    stats_p = d.with_name("real_messages_stats.json")
    meta = {"data_source": "REAL (UCI SMS Spam Collection" + (" + public phishing-email corpus)" if len(srcs) == 2 else " only; email corpus missing)"), "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "algorithm": chosen, "algorithm_family": fam, "seed": a.seed, "preprocess_version": VERSION, "sklearn_version": sklearn.__version__,
            "vectorizer": "TfidfVectorizer(word 1-2grams, min_df=2, sublinear_tf, max_features=60000)", "decision_threshold": round(thr, 3),
            "dataset_file": d.name, "dataset_sha256": hashlib.sha256(d.read_bytes()).hexdigest(), "preparation": json.loads(stats_p.read_text()) if stats_p.exists() else {},
            "dataset": {"total": int(len(df)), "ham": int(cnt.get(0, 0)), "spam": int(cnt.get(1, 0)), "train": int(len(tr_i)), "test": int(len(te_i)),
                        "by_source": {s: int((df.source == s).sum()) for s in srcs}}, "split": f"stratified (source,label) {int((1 - a.test_size) * 100)}/{int(a.test_size * 100)}, seed {a.seed}; near-duplicates removed in preparation"}
    out = {**meta, "model_selection_cv_on_train": {n: {k: v for k, v in r.items() if k != "_oof"} for n, r in table.items()}, "chosen_by": "highest CV PR-AUC on the training split (ties: recall)",
           "finalists_on_test": finalists, "test_metrics": res, "test_metrics_per_source": per_source, "cross_source_transfer": transfer,
           "limitations": ["Binary task: HAM vs SPAM/PHISHING. 'Spam' (unwanted promotions) and 'phishing' (fraud) are different threats and are not separated.",
                           "SMS data is English, UK/Singapore, collected ~2002-2011; e-mail data are older English corpora; modern Indian/Hinglish scams, UPI/KYC lures and other languages are poorly covered.",
                           "The two corpora differ strongly in length and style (see cross_source_transfer): a model trained on one generalises worse to the other.",
                           "Labels come from the dataset publishers; some label noise is expected.", "Test-set metrics do not guarantee real-world performance."]}
    md = Path(a.model_dir); md.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, md / "message_clf.joblib"); joblib.dump(vz, md / "message_vectorizer.joblib"); (md / "message_metrics.json").write_text(json.dumps(out, indent=2))
    r = res["at_0.5"]; t = res["at_tuned_threshold"]
    print(f"\nSelected {chosen} (CV PR-AUC {table[chosen]['cv_pr_auc']}). Train {len(tr_i)} / test {len(te_i)}.\n  @0.50 precision {r['precision']:.3f} recall {r['recall']:.3f} F1 {r['f1']:.3f} ROC-AUC {r['roc_auc']} PR-AUC {r['pr_auc']} confusion {r['confusion_matrix']}\n"
          f"  @{thr:.2f} precision {t['precision']:.3f} recall {t['recall']:.3f} F1 {t['f1']:.3f}\nCross-source transfer: " + (json.dumps({k: v['f1'] for k, v in transfer.items()}) or "n/a")
          + "\nTest-set metrics do not guarantee real-world performance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
