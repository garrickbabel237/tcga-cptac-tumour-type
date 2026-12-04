"""External evaluation on CPTAC.

Each model is tuned on the full TCGA cohort with the same participant-grouped three-fold inner search
used in the nested cross-validation (criterion: log loss), refitted on all TCGA participants, and
applied unchanged to CPTAC tumours. No CPTAC data are used for any fitting step.

usage: python external.py [--models lr,svm,xgb,mlp]
"""
import argparse, json, os, time
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.neural_network import MLPClassifier
from common import load, CLASSES
from nested_cv import CONFIGS, models, pipeline, MLP_SEEDS

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "results")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="lr,svm,xgb,mlp"); ap.add_argument("--config", default="main")
    a = ap.parse_args(); cfg = CONFIGS[a.config]
    X, y, groups, s, g = load("tcga")
    Xe, ye, _, se, _ = load("cptac")
    excl = (g.is_chrY | g.is_xist).values
    out = dict(config=a.config, n_train=int(len(y)), cptac_barcodes=se.participant.tolist(),
               cptac_label=se.label.tolist(), models={})
    for m in a.models.split(","):
        t0 = time.time()
        est, grid = models(seed=0)[m]
        gs = GridSearchCV(pipeline(cfg, est, excl), grid, scoring="neg_log_loss",
                          cv=StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=2026), n_jobs=2, refit=True)
        gs.fit(X, y, groups=groups)
        if m == "mlp":
            probs = []
            for sd in MLP_SEEDS:
                p = pipeline(cfg, MLPClassifier(early_stopping=True, validation_fraction=0.15, max_iter=300,
                                                n_iter_no_change=10, random_state=sd), excl)
                p.set_params(**gs.best_params_); p.fit(X, y); probs.append(p.predict_proba(Xe))
            P = np.mean(probs, 0)
            out["models"][m] = dict(best={k: str(v) for k, v in gs.best_params_.items()}, proba=P.round(6).tolist(),
                                    proba_seeds=[pp.round(6).tolist() for pp in probs])
        else:
            P = gs.predict_proba(Xe)
            out["models"][m] = dict(best={k: str(v) for k, v in gs.best_params_.items()}, proba=P.round(6).tolist())
        out["models"][m]["seconds"] = time.time() - t0
        k = ye >= 0
        print(m, gs.best_params_, "external accuracy", round(float((P[k].argmax(1) == ye[k]).mean()), 4), round(time.time() - t0), "s", flush=True)
        json.dump(out, open(os.path.join(OUT, f"external_{a.config}.json"), "w"))


if __name__ == "__main__":
    main()
