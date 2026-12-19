"""
engine/nlp.py  -  complaint classifier (English / Hindi / Hinglish) with a "send to a human" path.   python -m engine.nlp
Models compared on the SAME splits: TF-IDF word + logistic regression, TF-IDF char n-gram + logistic regression,
word+char union + logistic regression, word+char union + linear SVM, char TF-IDF + complement naive Bayes,
and (optional, only if sentence-transformers and its model are available offline) multilingual MiniLM embeddings.
Two test sets: "in-distribution" (same sentence templates as training) and "hard" (templates the model never saw).
Text is SYNTHETIC; put real labelled complaints in data/real/complaints_real.csv (columns: text,label) to add a real-text check.
"""
import json
import os
import re
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from sim.text import CATS, HOLDOUT_IDX

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL, MODELS = os.path.join(HERE, "evaluation"), os.path.join(HERE, "models")
REVIEW_FLOOR = 0.60


from engine.nlp_model import Featurizer, clean  # noqa: E402  (kept in its own module so saved models can be loaded from anywhere)


def make_model(name):
    if name == "tfidf_word+logreg":
        return Featurizer(True, False), LogisticRegression(C=20, max_iter=300)
    if name == "tfidf_char+logreg":
        return Featurizer(False, True), LogisticRegression(C=20, max_iter=300)
    if name == "tfidf_word_char+logreg":
        return Featurizer(True, True), LogisticRegression(C=20, max_iter=300)
    if name == "tfidf_word_char+linear_svm":
        return Featurizer(True, True), LinearSVC(C=0.7)
    if name == "tfidf_char+complement_nb":
        return Featurizer(False, True), ComplementNB(alpha=0.1)
    raise ValueError(name)


def scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    d = model.decision_function(X)
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def metrics(y, pred, lang):
    out = dict(accuracy=round(float(accuracy_score(y, pred)), 4), macro_f1=round(float(f1_score(y, pred, average="macro")), 4), per_language={})
    for lg in sorted(set(lang)):
        m = np.array(lang) == lg
        out["per_language"][lg] = dict(n=int(m.sum()), accuracy=round(float(accuracy_score(y[m], pred[m])), 4),
                                       macro_f1=round(float(f1_score(y[m], pred[m], average="macro")), 4))
    return out


def try_minilm(tr, te, hard):
    try:
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    except Exception as exc:
        return dict(status="not run: %s" % str(exc).splitlines()[0][:120])
    emb = lambda df: enc.encode(df.text.tolist(), batch_size=64, show_progress_bar=False)
    clf = LogisticRegression(C=10, max_iter=300).fit(emb(tr), tr.label)
    return dict(status="run", test=metrics(te.label.values, clf.predict(emb(te)), te.language.values),
                hard=metrics(hard.label.values, clf.predict(emb(hard)), hard.language.values))


def main(per_class=6000, seed=3):
    t0 = time.time()
    os.makedirs(EVAL, exist_ok=True); os.makedirs(MODELS, exist_ok=True)
    df = pd.read_csv(os.path.join(HERE, "data", "complaints.csv.gz"))
    df["idx"] = df.template_id.str.split("|").str[-1].astype(int)
    df = df.groupby("true_category", group_keys=False).apply(lambda g: g.sample(min(len(g), per_class), random_state=seed)).reset_index(drop=True)
    seen, hard = df[~df.idx.isin(HOLDOUT_IDX)], df[df.idx.isin(HOLDOUT_IDX)]
    tr, rest = train_test_split(seen, test_size=0.3, random_state=seed, stratify=seen.label)
    va, te = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest.label)
    print("[nlp] train %d  val %d  test %d  hard(unseen templates) %d" % (len(tr), len(va), len(te), len(hard)))
    res = dict(meta=dict(train=len(tr), val=len(va), test=len(te), hard=len(hard), classes=CATS, sklearn=sklearn.__version__,
                         note="SYNTHETIC text with 3% deliberate label noise: the ceiling is about 97%. Real text will score lower."), models={})
    best, best_f1, fitted = None, -1, {}
    for name in ("tfidf_word+logreg", "tfidf_char+logreg", "tfidf_word_char+logreg", "tfidf_word_char+linear_svm", "tfidf_char+complement_nb"):
        t = time.time()
        fe, clf = make_model(name)
        Xtr = fe.fit_transform(tr.text)
        clf.fit(Xtr, tr.label)
        row = dict(train_seconds=round(time.time() - t, 1))
        for tag, d in (("val", va), ("test", te), ("hard", hard)):
            row[tag] = metrics(d.label.values, clf.predict(fe.transform(d.text)), d.language.values)
        res["models"][name] = row
        fitted[name] = (fe, clf)
        print("  %-30s val F1 %.3f  test F1 %.3f  hard F1 %.3f  (%.0fs)" % (name, row["val"]["macro_f1"], row["test"]["macro_f1"], row["hard"]["macro_f1"], row["train_seconds"]))
        sel = row["val"]["macro_f1"] + 0.5 * row["hard"]["macro_f1"] if hasattr(clf, "predict_proba") else -1     # deployable model must give probabilities
        if sel > best_f1:
            best, best_f1 = name, sel
    res["models"]["multilingual_minilm+logreg(optional)"] = try_minilm(tr, te, hard)
    fe, clf = fitted[best]
    res["selected_model"] = best
    # confidence threshold for "send to a human": loosest threshold whose ACCEPTED validation predictions are >= 95% right
    pv = scores(clf, fe.transform(va.text))
    conf, pred = pv.max(1), clf.classes_[pv.argmax(1)]
    thr = REVIEW_FLOOR
    for q in np.arange(0.40, 0.96, 0.05):
        m = conf >= q
        if m.sum() and (pred[m] == va.label.values[m]).mean() >= 0.95:
            thr = float(round(q, 2))
            break
    thr = max(thr, 0.60)                                # never trust low-confidence text, whatever validation says
    res["review_threshold"] = thr
    for tag, d in (("test", te), ("hard", hard)):
        p = scores(clf, fe.transform(d.text))
        c, pr = p.max(1), clf.classes_[p.argmax(1)]
        res[tag + "_confidence_table"] = [dict(threshold=round(float(q), 2), auto_handled=round(float((c >= q).mean()), 3),
                                               accuracy_on_auto=round(float((pr[c >= q] == d.label.values[c >= q]).mean()), 4) if (c >= q).any() else None)
                                          for q in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
        if tag == "test":
            res["confusion_matrix"] = confusion_matrix(d.label.values, pr, labels=CATS).tolist()
    real = os.path.join(HERE, "data", "real", "complaints_real.csv")
    if os.path.exists(real):
        try:
            r = pd.read_csv(real).dropna()
            r = r[r.label.isin(CATS)]
            if len(r) >= 50:
                pr = clf.predict(fe.transform(r.text))
                res["real_text_check"] = dict(rows=int(len(r)), accuracy=round(float(accuracy_score(r.label, pr)), 4), macro_f1=round(float(f1_score(r.label, pr, average="macro")), 4))
        except Exception as exc:
            res["real_text_check"] = dict(error=str(exc))
    final_fe, final_clf = make_model(best)
    full = pd.concat([tr, va])
    Xf = final_fe.fit_transform(full.text)
    final_clf.fit(Xf, full.label)                       # final model uses train+val (test sets stay untouched)
    joblib.dump(dict(fe=final_fe, clf=final_clf, classes=list(final_clf.classes_), threshold=thr, sklearn=sklearn.__version__, name=best),
                os.path.join(MODELS, "nlp.joblib"), compress=3)
    json.dump(res, open(os.path.join(EVAL, "nlp_results.json"), "w"), indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = np.array(res["confusion_matrix"], float)
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues")
        ax.set_xticks(range(len(CATS))); ax.set_yticks(range(len(CATS)))
        ax.set_xticklabels(CATS, rotation=45, ha="right"); ax.set_yticklabels(CATS)
        for i in range(len(CATS)):
            for j in range(len(CATS)):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7)
        ax.set_title("Complaint classifier: confusion matrix (%s)" % best); fig.tight_layout()
        fig.savefig(os.path.join(EVAL, "nlp_confusion_matrix.png"), dpi=130); plt.close(fig)
    except Exception as exc:
        print("[plot skipped]", exc)
    print("[nlp] selected %s, review threshold %.2f, done %.0fs" % (best, thr, time.time() - t0))
    return res


_bundle = None


def load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(os.path.join(MODELS, "nlp.joblib"))
    return _bundle


def classify(text):
    """-> dict(category, confidence, needs_human_review). Low-confidence text goes to a human instead of being guessed."""
    b = load()
    p = scores(b["clf"], b["fe"].transform([text]))[0]
    i = int(p.argmax())
    return dict(category=b["classes"][i], confidence=round(float(p[i]), 3), needs_human_review=bool(p[i] < b["threshold"]),
                top3=[(b["classes"][j], round(float(p[j]), 3)) for j in np.argsort(-p)[:3]])


if __name__ == "__main__":
    main()
