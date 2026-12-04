"""Repeated, participant-grouped, stratified nested cross-validation.

All preprocessing (gene filter, optional log transform, scaling) lives inside the sklearn
Pipeline, so it is re-fitted on each training fold and never sees the test fold.
Every model is tuned with the same inner StratifiedGroupKFold and the same criterion
(multiclass log loss). Out-of-fold probabilities are saved for every outer test sample.

usage: python nested_cv.py --config main [--repeats 3] [--models lr,svm,xgb,mlp]
"""
import argparse, json, os, time
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from common import load, TopVariance

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

CONFIGS = {
    # name: (k genes, exclude chrY+XIST, input scale, standardise)
    "main":        dict(k=5000, excl=False, raw=False, scale=True),
    "no_sexgenes": dict(k=5000, excl=True,  raw=False, scale=True),
    "raw_tpm":     dict(k=5000, excl=False, raw=True,  scale=True),
    "no_scaling":  dict(k=5000, excl=False, raw=False, scale=False),
    "raw_noscale": dict(k=5000, excl=False, raw=True,  scale=False),
    "k1000":       dict(k=1000, excl=False, raw=False, scale=True),
    "k100":        dict(k=100,  excl=False, raw=False, scale=True),
    "k20":         dict(k=20,   excl=False, raw=False, scale=True),
}


def unlog(X):
    return np.power(2.0, X, dtype=np.float32) - 1.0


def models(seed):
    return {
        "lr": (LogisticRegression(max_iter=3000, random_state=seed),
               {"clf__C": [1e-3, 1e-2, 1e-1, 1.0]}),
        "svm": (SVC(probability=True, random_state=seed),
                {"clf__kernel": ["linear", "rbf"], "clf__C": [0.1, 1.0, 10.0]}),
        "xgb": (XGBClassifier(n_estimators=100, tree_method="hist", max_bin=64, subsample=0.8,
                              colsample_bytree=0.3, n_jobs=1, random_state=seed,
                              eval_metric="mlogloss"),
                {"clf__max_depth": [3, 6], "clf__learning_rate": [0.1, 0.3]}),
        "mlp": (MLPClassifier(early_stopping=True, validation_fraction=0.15, max_iter=300,
                              n_iter_no_change=10, random_state=seed),
                {"clf__hidden_layer_sizes": [(256,), (256, 128)], "clf__alpha": [1e-4, 1e-2]}),
    }


def pipeline(cfg, clf, excl_mask):
    steps = []
    if cfg["raw"]:
        steps.append(("unlog", FunctionTransformer(unlog)))
    steps.append(("filter", TopVariance(k=cfg["k"], exclude=excl_mask if cfg["excl"] else None)))
    if cfg["scale"]:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


MLP_SEEDS = [0, 1, 2, 3, 4]


def run_fold(X, y, groups, tr, te, name, cfg, excl, rep, fold):
    est, grid = models(seed=0)[name]
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=1000 * rep + fold)
    gs = GridSearchCV(pipeline(cfg, est, excl), grid, scoring="neg_log_loss", cv=inner,
                      n_jobs=1, refit=True)
    t0 = time.time()
    gs.fit(X[tr], y[tr], groups=groups[tr])
    res = dict(rep=rep, fold=fold, model=name, test_idx=te.tolist(),
               best=gs.best_params_, inner_logloss=-gs.best_score_)
    if name == "mlp":
        # several independent MLP runs at the tuned configuration (seeds differ in init/batching)
        probs = []
        for s in MLP_SEEDS:
            p = pipeline(cfg, MLPClassifier(early_stopping=True, validation_fraction=0.15,
                                            max_iter=300, n_iter_no_change=10, random_state=s), excl)
            p.set_params(**gs.best_params_)
            p.fit(X[tr], y[tr])
            probs.append(p.predict_proba(X[te]).tolist())
        res["proba_seeds"] = probs
        res["proba"] = np.mean(probs, axis=0).tolist()
    else:
        res["proba"] = gs.predict_proba(X[te]).tolist()
    if name == "xgb":
        res["selected_genes"] = gs.best_estimator_.named_steps["filter"].idx_.tolist()
    res["seconds"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="main")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--models", default="lr,svm,xgb,mlp")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N outer folds")
    a = ap.parse_args()
    cfg = CONFIGS[a.config]
    X, y, groups, s, g = load()
    excl = (g.is_chrY | g.is_xist).values
    tasks = []
    for rep in range(a.repeats):
        outer = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=rep)
        for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
            assert not set(groups[tr]) & set(groups[te])
            for m in a.models.split(","):
                tasks.append((tr, te, m, rep, fold))
    if a.limit:
        tasks = tasks[: a.limit]
    os.makedirs(OUT, exist_ok=True)
    out = Parallel(n_jobs=a.jobs, verbose=5, max_nbytes="50M")(
        delayed(run_fold)(X, y, groups, tr, te, m, cfg, excl, rep, fold)
        for tr, te, m, rep, fold in tasks)
    path = os.path.join(OUT, f"cv_{a.config}_{a.models.replace(',', '-')}.json")
    json.dump(dict(config=a.config, cfg=cfg, n=int(len(y)), results=out), open(path, "w"))
    print("saved", path, "fit seconds:", {m: round(sum(r["seconds"] for r in out if r["model"] == m)) for m in a.models.split(",")})


if __name__ == "__main__":
    main()
