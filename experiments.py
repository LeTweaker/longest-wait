"""Model comparison on the development rescuers only (the held-back test rescuers are never read here).

    .venv/Scripts/python experiments.py data/train.csv
"""
import csv, hashlib, math, re, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def is_test(rescuer):
    """A fixed fifth of rescuers, chosen by hash, is held back for the final check."""
    return int(hashlib.sha256(rescuer.encode()).hexdigest(), 16) % 5 == 0


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    counts = {}
    for r in rows:
        counts[r["RescuerID"]] = counts.get(r["RescuerID"], 0) + 1
    for r in rows:
        r["RescuerCount"] = counts[r["RescuerID"]]
    return rows


NO_NAME = re.compile(r"^\s*$|no\s*name|not\s*named|unnamed|nameless|^\W*$", re.I)


def base(r):
    n = lambda k: float(r[k] or 0)
    return {
        "is_cat": n("Type") == 2, "log_age": math.log1p(n("Age")), "is_female": n("Gender") == 2,
        "size": n("MaturitySize"), "fur": n("FurLength"), "mixed": n("Breed1") == 307 or n("Breed2") > 0,
        "vaccinated": n("Vaccinated") == 1, "dewormed": n("Dewormed") == 1, "sterilized": n("Sterilized") == 1,
        "unwell": n("Health") > 1, "group": n("Quantity") > 1, "has_fee": n("Fee") > 0,
        "log_photos": math.log1p(n("PhotoAmt")), "has_video": n("VideoAmt") > 0,
        "log_desc": math.log1p(len(r["Description"] or "")),
    }


def extra(r):
    n = lambda k: float(r[k] or 0)
    age = n("Age")
    out = {
        "log_rescuer": math.log1p(r["RescuerCount"]),
        "no_name": bool(NO_NAME.search(r["Name"] or "")),
        "age_0_2": age <= 2, "age_3_6": 3 <= age <= 6, "age_7_12": 7 <= age <= 12, "age_37": age >= 37,
        "log_qty": math.log1p(n("Quantity")), "log_fee": math.log1p(n("Fee")),
        "vacc_unsure": n("Vaccinated") == 3, "deworm_unsure": n("Dewormed") == 3, "steril_unsure": n("Sterilized") == 3,
        "gender_group": n("Gender") == 3, "colors": sum(n(c) > 0 for c in ("Color1", "Color2", "Color3")),
        "no_photo": n("PhotoAmt") == 0, "photos_5": n("PhotoAmt") >= 5,
        "words": math.log1p(len((r["Description"] or "").split())),
        "cat_x_age": (n("Type") == 2) * math.log1p(age),
    }
    for b in (265, 266, 299, 264, 218, 141, 205, 179):
        out["breed_%d" % b] = n("Breed1") == b
    for c in range(1, 8):
        out["color_%d" % c] = n("Color1") == c
    for s in (41326, 41401, 41327, 41336, 41330):
        out["state_%d" % s] = n("State") == s
    return out


def raw(r):
    keys = ("Type Age Breed1 Breed2 Gender Color1 Color2 Color3 MaturitySize FurLength Vaccinated Dewormed "
            "Sterilized Health Quantity Fee State VideoAmt PhotoAmt").split()
    out = {k: float(r[k] or 0) for k in keys}
    out.update(desc_len=len(r["Description"] or ""), words=len((r["Description"] or "").split()),
               no_name=float(bool(NO_NAME.search(r["Name"] or ""))), rescuer=r["RescuerCount"])
    return out


def matrix(rows, *makers, drop=()):
    dicts = [{k: v for m in makers for k, v in m(r).items() if k not in drop} for r in rows]
    names = list(dicts[0])
    return np.array([[float(d[k]) for k in names] for d in dicts]), names


def main(path):
    rows = [r for r in load(path) if not is_test(r["RescuerID"])]
    y = np.array([int(r["AdoptionSpeed"]) == 4 for r in rows], dtype=int)
    groups = np.array([r["RescuerID"] for r in rows])
    text = [(r["Description"] or "").lower() for r in rows]
    splits = list(GroupKFold(n_splits=5).split(rows, y, groups))
    print("development rows", len(rows), "still waiting", round(y.mean(), 4))

    def score(name, fit_predict):
        p = np.zeros(len(rows))
        for tr, va in splits:
            p[va] = fit_predict(tr, va)
        aucs = [roc_auc_score(y[va], p[va]) for _, va in splits]
        top = y[np.argsort(-p)[: len(p) // 5]].mean()
        print("%-46s auc %.4f (%.3f-%.3f)  logloss %.4f  top fifth %.3f" % (name, roc_auc_score(y, p), min(aucs), max(aucs), log_loss(y, p), top))
        return p

    def linear(X):
        return lambda tr, va: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]

    def boosted(X, **kw):
        args = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=7)
        args.update(kw)
        return lambda tr, va: HistGradientBoostingClassifier(**args).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]

    def text_score(tr, va, **kw):
        vec = TfidfVectorizer(min_df=5, max_features=20000, ngram_range=(1, 2), sublinear_tf=True, **kw)
        return LogisticRegression(C=1.0, max_iter=2000).fit(vec.fit_transform([text[i] for i in tr]), y[tr]).predict_proba(vec.transform([text[i] for i in va]))[:, 1]

    Xb, _ = matrix(rows, base)
    Xe, names = matrix(rows, base, extra)
    Xn, _ = matrix(rows, base, extra, drop=("log_rescuer",))
    Xr, _ = matrix(rows, raw)
    Xrn, _ = matrix(rows, raw, drop=("rescuer",))
    score("1 linear, 15 listing facts (current)", linear(Xb))
    score("2 linear, + extra facts, no rescuer size", linear(Xn))
    score("3 linear, + extra facts", linear(Xe))
    score("4 description words only", text_score)
    score("5 boosted trees, raw columns, no rescuer size", boosted(Xrn))
    score("6 boosted trees, raw columns", boosted(Xr))

    def stacked(X, model):
        """Add the description-words score as one more column, computed out of fold so it cannot leak."""
        def run(tr, va):
            Z = np.column_stack([X, np.zeros(len(X))])
            for a, b in GroupKFold(n_splits=4).split(tr, y[tr], groups[tr]):
                Z[tr[b], -1] = text_score(tr[a], tr[b])
            Z[va, -1] = text_score(tr, va)
            return model(Z)(tr, va)
        return run

    score("7 linear, + extra facts + description words", stacked(Xe, linear))
    score("8 boosted trees + description words", stacked(Xr, boosted))
    p_lin = score("3 again (for blend)", linear(Xe))
    p_gbm = score("6 again (for blend)", boosted(Xr))
    blend = (p_lin + p_gbm) / 2
    print("%-46s auc %.4f  logloss %.4f" % ("9 average of 3 and 6", roc_auc_score(y, blend), log_loss(y, blend)))

    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(Xe, y)
    w = sorted(zip(model[-1].coef_[0], names), key=lambda t: -abs(t[0]))
    print("largest linear weights:", ", ".join("%s %+.2f" % (n, c) for c, n in w[:14]))


if __name__ == "__main__":
    main(sys.argv[1])
