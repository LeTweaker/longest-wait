"""Longest Wait: which pets are likely still waiting after 100 days?

Trains a small boosted-tree model on 11 listing facts and exports it as JSON for the browser.
With no argument it generates SYNTHETIC profiles in the layout of PetFinder.my Adoption Prediction:

    python train.py                    # synthetic demo data
    python train.py data/train.csv     # real data (competition rules apply)
"""
import csv, hashlib, json, math, os, random, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 7
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
# Breed1 codes: 307 mixed breed (dogs); 266, 265, 264 domestic short, medium, long hair; 299 tabby. Others: 5.
BREEDS = {307: 0, 266: 1, 265: 2, 264: 3, 299: 4}
FACTS = ["Type", "Age", "Gender", "MaturitySize", "FurLength", "Breed", "SecondBreed", "Health", "Quantity", "PhotoAmt",
         "DescriptionLength"]
CAN_ONLY_HELP = ("PhotoAmt", "DescriptionLength")  # the model may not learn that more of these lengthens a wait


def facts(r):
    """The 11 listing facts the model sees. Fee, state, colour, name and video were tested and added nothing.

    Vaccination, deworming and sterilisation are left out on purpose: in this data they go with longer waits,
    and a tool for shelters must never be a reason to withhold care. Leaving them out costs under 0.01 AUC (0.743 to 0.737 in cross-validation)."""
    n = lambda k: float(r.get(k) or 0)
    return [n("Type"), n("Age"), n("Gender"), n("MaturitySize"), n("FurLength"), float(BREEDS.get(int(n("Breed1")), 5)),
            float(n("Breed2") > 0), n("Health"), n("Quantity"), n("PhotoAmt"), float(len(r.get("Description") or ""))]


def first_version(r):
    """The 15 hand-made inputs of the first linear model (vet care included), kept as a baseline."""
    f = dict(zip(FACTS, facts(r)))
    care = lambda k: float(r.get(k) or 0) == 1
    return [f["Type"] == 2, math.log1p(f["Age"]), f["Gender"] == 2, f["MaturitySize"], f["FurLength"],
            f["Breed"] == 0 or f["SecondBreed"], care("Vaccinated"), care("Dewormed"), care("Sterilized"),
            f["Health"] > 1, f["Quantity"] > 1, float(r.get("Fee") or 0) > 0, math.log1p(f["PhotoAmt"]),
            float(r.get("VideoAmt") or 0) > 0, math.log1p(f["DescriptionLength"])]


def boosted():
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=1.0,
        early_stopping=False, monotonic_cst=[-1 if f in CAN_ONLY_HELP else 0 for f in FACTS], random_state=SEED)


def linear():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))


def is_test(rescuer):
    """A fixed fifth of rescuers, chosen by hash, is held back for one final check."""
    return int(hashlib.sha256(str(rescuer).encode()).hexdigest(), 16) % 5 == 0


def synthetic(n=6000, seed=SEED):
    """Made-up profiles. The relationship below is invented, so metrics on it prove only that the code runs."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        typ = 1 if rng.random() < 0.55 else 2
        age = int(min(180, rng.expovariate(1 / 12)) + 1)
        photos = min(12, int(rng.expovariate(1 / 3.5)))
        desc = int(min(1200, rng.expovariate(1 / 260)))
        named = rng.random() < 0.25
        breed = rng.randint(1, 240) if named else (307 if typ == 1 else rng.choice([266, 266, 266, 265, 264, 299]))
        r = {
            "PetID": "demo%05d" % i, "RescuerID": "rescuer%04d" % rng.randint(1, n // 4), "Type": typ, "Age": age,
            "Gender": rng.choice([1, 1, 2, 2, 2, 3]), "Breed1": breed, "Breed2": 0 if rng.random() < 0.8 else 307,
            "MaturitySize": rng.choice([1, 2, 2, 2, 3, 3]), "FurLength": rng.choice([1, 1, 2, 3]),
            "Vaccinated": rng.choice([1, 2, 2, 3]), "Dewormed": rng.choice([1, 1, 2, 3]),
            "Sterilized": rng.choice([1, 2, 2, 3]), "Health": 1 if rng.random() < 0.95 else 2,
            "Quantity": 1 if rng.random() < 0.8 else rng.randint(2, 6), "Fee": 0, "VideoAmt": 0,
            "PhotoAmt": photos, "Description": "x" * desc,
        }
        z = (-1.0 + 0.55 * math.log1p(age) - 0.75 * math.log1p(photos) - 0.12 * math.log1p(desc)
             + 0.35 * (r["MaturitySize"] - 2) + 0.45 * (not named) + 0.9 * (r["Health"] > 1)
             + 0.4 * (r["Quantity"] > 1) - 0.25 * (typ == 2) + rng.gauss(0, 0.6))
        r["AdoptionSpeed"] = 4 if rng.random() < 1 / (1 + math.exp(-z)) else rng.choice([0, 1, 2, 2, 3, 3])
        rows.append(r)
    return rows


def out_of_fold(make, X, y, groups, k=5):
    """Predict every row with a model that never saw its rescuer."""
    p, per_fold = np.zeros(len(y)), []
    for tr, va in GroupKFold(n_splits=k).split(X, y, groups):
        p[va] = make().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        per_fold.append(roc_auc_score(y[va], p[va]))
    return p, per_fold


def export_trees(model):
    """Flatten the fitted trees: f = fact index (-1 for a leaf), t = threshold (go left when value <= t)."""
    trees = []
    for (tree,) in model._predictors:
        nodes = tree.nodes
        trees.append({
            "f": [-1 if nd["is_leaf"] else int(nd["feature_idx"]) for nd in nodes],
            "t": [0 if nd["is_leaf"] else float(nd["num_threshold"]) for nd in nodes],
            "l": [int(nd["left"]) for nd in nodes], "r": [int(nd["right"]) for nd in nodes],
            "v": [float(nd["value"]) if nd["is_leaf"] else 0 for nd in nodes],
        })
    return {"base": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def main(path=None):
    real = bool(path)
    if real:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = synthetic()
    X = np.array([facts(r) for r in rows])
    X1 = np.array([first_version(r) for r in rows], dtype=float)
    y = np.array([int(r["AdoptionSpeed"]) == 4 for r in rows], dtype=int)  # 4 = not adopted after 100 days
    groups = np.array([r["RescuerID"] for r in rows])
    test = np.array([is_test(g) for g in groups])
    dev = ~test
    photo = [FACTS.index("PhotoAmt")]

    # 1. Compare on the development rescuers, each row predicted by a model that never saw its rescuer.
    p_dev, folds = out_of_fold(boosted, X[dev], y[dev], groups[dev])
    p_lin, _ = out_of_fold(linear, X1[dev], y[dev], groups[dev])
    p_one, _ = out_of_fold(linear, np.log1p(X[dev][:, photo]), y[dev], groups[dev])
    # 2. One final check on rescuers that were never used to choose anything.
    dev_model = boosted().fit(X[dev], y[dev])
    p_test = dev_model.predict_proba(X[test])[:, 1]
    # The sponsor board ignores what a rescuer controls: photos and description are set to the usual values.
    X_board = X[test].copy()
    for name in CAN_ONLY_HELP:
        X_board[:, FACTS.index(name)] = np.median(X[dev][:, FACTS.index(name)])
    p_board = dev_model.predict_proba(X_board)[:, 1]
    order = np.argsort(-p_test)
    fifths = np.array_split(order, 5)
    rate = float(y[dev].mean())
    metrics = {
        "rows_dev": int(dev.sum()), "rows_test": int(test.sum()), "base_rate": float(y[test].mean()),
        "auc": float(roc_auc_score(y[test], p_test)), "auc_dev": float(roc_auc_score(y[dev], p_dev)),
        "auc_low": float(min(folds)), "auc_high": float(max(folds)),
        "auc_first_version": float(roc_auc_score(y[dev], p_lin)), "auc_photos_only": float(roc_auc_score(y[dev], p_one)),
        "log_loss": float(log_loss(y[test], p_test)), "log_loss_baseline": float(log_loss(y[test], np.full(test.sum(), rate))),
        "top_fifth_rate": float(y[test][fifths[0]].mean()),
        "auc_board": float(roc_auc_score(y[test], p_board)),
        "top_fifth_board": float(y[test][np.argsort(-p_board)[: test.sum() // 5]].mean()),
        "fifths": [[float(p_test[f].mean()), float(y[test][f].mean())] for f in fifths],
    }
    # 3. The shipped model learns from every row.
    final = boosted().fit(X, y)
    typical = [float(np.bincount(c.astype(int)).argmax()) if len(np.unique(c)) <= 6 else float(np.median(c)) for c in X.T]
    model = {"synthetic": not real, "facts": FACTS, "typical": typical, "metrics": metrics, **export_trees(final)}

    # Demo board: invented pets only. Real rows are never copied into the site.
    names = ("Biscuit Mango Pepper Nori Juniper Tofu Clover Bean Maple Olive Ziggy Luna Basil Peanut Mochi "
             "Fig Sunny Pickle Coco Willow Rusty Miso Poppy Teddy").split()
    pool = synthetic(400, seed=99)
    as_pet = lambda r: dict(zip(FACTS, facts(r)))
    pets = [{**as_pet(r), "id": name.lower(), "name": name} for name, r in zip(names, pool)]
    p_pool = final.predict_proba(np.array([facts(r) for r in pool]))[:, 1]
    parity = [{"pet": as_pet(r), "p": float(p)} for r, p in zip(pool, p_pool)]
    site = os.path.join(HERE, "site")
    os.makedirs(site, exist_ok=True)
    with open(os.path.join(site, "data.js"), "w", encoding="utf-8") as f:
        f.write("globalThis.MODEL = %s;\nglobalThis.PETS = %s;\n" % (json.dumps(model, separators=(",", ":")), json.dumps(pets)))
    with open(os.path.join(HERE, "parity.json"), "w", encoding="utf-8") as f:
        json.dump(parity, f)
    print("REAL data" if real else "SYNTHETIC data (numbers below mean nothing about real pets)")
    for k, v in metrics.items():
        print("  %-18s %s" % (k, round(v, 4) if isinstance(v, float) else [[round(a, 3), round(b, 3)] for a, b in v] if isinstance(v, list) else v))
    print("  model size         %d trees, %d KB" % (len(model["trees"]), os.path.getsize(os.path.join(site, "data.js")) // 1024))


if __name__ == "__main__":
    main(next((a for a in sys.argv[1:] if a.endswith(".csv")), None))
