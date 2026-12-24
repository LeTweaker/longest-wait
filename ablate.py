"""Which listing facts earn their place? Development rescuers only."""
import math, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from experiments import load, is_test, NO_NAME

GROUPS = {
    "species": ["Type"], "age": ["Age"], "sex": ["Gender"], "size": ["MaturitySize"], "fur": ["FurLength"],
    "breed": ["breed", "second_breed"], "vet care": ["Vaccinated", "Dewormed", "Sterilized"], "health": ["Health"],
    "quantity": ["Quantity"], "fee": ["Fee"], "state": ["state"], "photos": ["PhotoAmt"], "video": ["VideoAmt"],
    "description": ["desc_len", "words"], "name": ["no_name"], "colour": ["Color1", "colors"],
}
BREEDS = {307: 0, 266: 1, 265: 2, 264: 3, 299: 4}
STATES = {41326: 0, 41401: 1, 41327: 2, 41336: 3, 41330: 4}

def listing(r):
    n = lambda k: float(r[k] or 0)
    d = {k: n(k) for k in "Type Age Gender MaturitySize FurLength Vaccinated Dewormed Sterilized Health Quantity Fee PhotoAmt VideoAmt Color1".split()}
    d.update(breed=BREEDS.get(int(n("Breed1")), 5), second_breed=float(n("Breed2") > 0), state=STATES.get(int(n("State")), 5),
             desc_len=len(r["Description"] or ""), words=len((r["Description"] or "").split()),
             no_name=float(bool(NO_NAME.search(r["Name"] or ""))), colors=sum(n(c) > 0 for c in ("Color1", "Color2", "Color3")))
    return d

rows = [r for r in load(sys.argv[1]) if not is_test(r["RescuerID"])]
y = np.array([int(r["AdoptionSpeed"]) == 4 for r in rows], dtype=int)
groups = np.array([r["RescuerID"] for r in rows])
splits = list(GroupKFold(n_splits=5).split(rows, y, groups))
dicts = [listing(r) for r in rows]
ALL = list(dicts[0])
CAT = ["breed", "state", "Color1", "Gender"]

def run(name, cols, mono=(), **kw):
    X = np.array([[d[c] for c in cols] for d in dicts])
    args = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=7,
                categorical_features=[c in CAT for c in cols] if kw.pop("cat", False) else None,
                monotonic_cst=[-1 if c in mono else 0 for c in cols])
    args.update(kw)
    p = np.zeros(len(rows))
    for tr, va in splits:
        p[va] = HistGradientBoostingClassifier(**args).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    print("%-44s auc %.4f  logloss %.4f  top fifth %.3f" % (name, roc_auc_score(y, p), log_loss(y, p), y[np.argsort(-p)[: len(p) // 5]].mean()))

run("all listing facts", ALL)
run("all, categories as categories", ALL, cat=True)
for g, cols in GROUPS.items():
    run("  without " + g, [c for c in ALL if c not in cols])
MONO = ["PhotoAmt", "VideoAmt", "desc_len"]
run("photos/video/description can only help", ALL, mono=MONO)
slim = [c for c in ALL if c not in ("Color1", "colors", "words")]
run("slim (no colour, no word count) + monotone", slim, mono=MONO)
for it, lr, leaves in ((150, 0.1, 15), (120, 0.08, 8), (200, 0.05, 8), (400, 0.03, 15), (80, 0.1, 8)):
    run("slim mono, %d trees lr %.2f leaves %d" % (it, lr, leaves), slim, mono=MONO, max_iter=it, learning_rate=lr, max_leaf_nodes=leaves)
