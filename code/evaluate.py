"""Metrics, calibration and statistical comparisons from saved out-of-fold probabilities.

usage: python evaluate.py results/cv_main_lr-svm-xgb-mlp.json [more result files ...]
Writes results/summary_<config>.json and results/tests_<config>.json.
"""
import json, os, sys, itertools
import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss,
                             roc_auc_score, confusion_matrix, recall_score)
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import load, CLASSES

K = len(CLASSES)
EPS = 1e-15


def brier(y, P):
    Y = np.eye(K)[y]
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def ece(y, P, bins=15):
    conf = P.max(1); pred = P.argmax(1); acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def metrics(y, P):
    pred = P.argmax(1)
    Pc = np.clip(P, EPS, 1); Pc = Pc / Pc.sum(1, keepdims=True)
    return dict(n=int(len(y)), errors=int((pred != y).sum()),
                accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"),
                macro_auc=roc_auc_score(y, Pc, multi_class="ovr", average="macro", labels=range(K)),
                log_loss=log_loss(y, Pc, labels=range(K)),
                brier=brier(y, P), ece=ece(y, P),
                recall={c: float(r) for c, r in zip(CLASSES, recall_score(y, pred, average=None, labels=range(K)))})


def clopper_pearson(k, n, a=0.05):
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def exact_mcnemar(c1, c2):
    """c1, c2: boolean arrays (correct). Exact two-sided binomial test on discordant pairs."""
    b = int(np.sum(c1 & ~c2)); c = int(np.sum(~c1 & c2))
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return b, c, p


def nadeau_bengio(d, n_train, n_test):
    """Corrected resampled t-test on per-fold differences d (J = folds x repeats)."""
    d = np.asarray(d, float); J = len(d); m = d.mean(); v = d.var(ddof=1)
    if v == 0:
        return float(m), float("nan"), 1.0 if m == 0 else 0.0
    t = m / np.sqrt((1 / J + n_test / n_train) * v)
    return float(m), float(t), float(2 * stats.t.sf(abs(t), J - 1))


def assemble(res, n):
    """-> {model: {rep: P (n x K)}} and per-fold records."""
    P = {}; folds = []
    for r in res:
        P.setdefault(r["model"], {}).setdefault(r["rep"], np.full((n, K), np.nan))
        P[r["model"]][r["rep"]][r["test_idx"]] = np.array(r["proba"])
        folds.append(r)
    return P, folds


def main(paths):
    X, y, groups, s, g = load()
    n = len(y)
    res = []; cfg = None
    for p in paths:
        d = json.load(open(p)); res += d["results"]; cfg = d["config"]
    P, folds = assemble(res, n)
    out = dict(config=cfg, n=n, class_counts={c: int((y == i).sum()) for i, c in enumerate(CLASSES)}, models={})
    rng = np.random.default_rng(0)
    for m, reps in P.items():
        per_rep = {rep: metrics(y, Pm) for rep, Pm in reps.items() if not np.isnan(Pm).any()}
        keys = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc", "log_loss", "brier", "ece"]
        summ = {k: dict(mean=float(np.mean([v[k] for v in per_rep.values()])),
                        min=float(np.min([v[k] for v in per_rep.values()])),
                        max=float(np.max([v[k] for v in per_rep.values()]))) for k in keys}
        r0 = per_rep[0]
        summ["rep0"] = r0
        summ["rep0_accuracy_cp95"] = clopper_pearson(r0["n"] - r0["errors"], r0["n"])
        summ["errors_per_repeat"] = [v["errors"] for v in per_rep.values()]
        # participant-level bootstrap of macro-AUC and balanced accuracy (repeat 0)
        P0 = reps[0]; bs = []
        for _ in range(1000):
            i = rng.integers(0, n, n)
            if len(np.unique(y[i])) < K:
                continue
            bs.append((balanced_accuracy_score(y[i], P0[i].argmax(1)),
                       roc_auc_score(y[i], P0[i], multi_class="ovr", average="macro")))
        bs = np.array(bs)
        summ["rep0_boot95"] = dict(balanced_accuracy=np.percentile(bs[:, 0], [2.5, 97.5]).tolist(),
                                   macro_auc=np.percentile(bs[:, 1], [2.5, 97.5]).tolist())
        summ["confusion_all_repeats"] = sum(confusion_matrix(y, Pm.argmax(1), labels=range(K))
                                            for Pm in reps.values()).tolist()
        summ["best_params"] = [dict(rep=f["rep"], fold=f["fold"], **{k: str(v) for k, v in f["best"].items()})
                               for f in folds if f["model"] == m]
        summ["fit_seconds"] = float(sum(f["seconds"] for f in folds if f["model"] == m))
        if any("proba_seeds" in f for f in folds if f["model"] == m):
            seed_acc = []  # per fold: accuracy of each seed
            for f in folds:
                if f["model"] != m:
                    continue
                yt = y[f["test_idx"]]
                seed_acc.append([accuracy_score(yt, np.argmax(ps, 1)) for ps in f["proba_seeds"]])
            seed_acc = np.array(seed_acc)
            # full-cohort accuracy of each single seed, per repeat
            per_seed = {}
            for sd in range(seed_acc.shape[1]):
                for rep in reps:
                    Ps = np.full((n, K), np.nan)
                    for f in folds:
                        if f["model"] == m and f["rep"] == rep:
                            Ps[f["test_idx"]] = np.array(f["proba_seeds"][sd])
                    per_seed.setdefault(sd, []).append(int((Ps.argmax(1) != y).sum()))
            summ["seed_errors_per_repeat"] = per_seed
            summ["seed_fold_acc_sd_mean"] = float(seed_acc.std(axis=1, ddof=1).mean())
            summ["seed_fold_acc_range_max"] = float((seed_acc.max(1) - seed_acc.min(1)).max())
        out["models"][m] = summ

    # misclassified samples (any model, repeat 0) for error analysis
    mis = {}
    for m, reps in P.items():
        idx = np.where(reps[0].argmax(1) != y)[0]
        mis[m] = [dict(barcode=s.sample_id.iloc[i], diagnosis=s.primary_diagnosis.iloc[i], sex=s.sex_inferred.iloc[i], true=CLASSES[y[i]], pred=CLASSES[int(reps[0][i].argmax())],
                       p_pred=float(reps[0][i].max()), p_true=float(reps[0][i][y[i]])) for i in idx]
    out["misclassified_rep0"] = mis

    # pairwise tests
    tests = dict(mcnemar=[], nadeau_bengio=[])
    models = sorted(P)
    pairs = list(itertools.combinations(models, 2))
    for a, b in pairs:
        ca = P[a][0].argmax(1) == y; cb = P[b][0].argmax(1) == y
        bb, cc, p = exact_mcnemar(ca, cb)
        tests["mcnemar"].append(dict(a=a, b=b, a_only_correct=bb, b_only_correct=cc, p=p))
        fa = {(f["rep"], f["fold"]): f for f in folds if f["model"] == a}
        fb = {(f["rep"], f["fold"]): f for f in folds if f["model"] == b}
        for metric in ("balanced_accuracy", "log_loss"):
            d = []; ntr = []; nte = []
            for key in sorted(fa):
                te = fa[key]["test_idx"]; yt = y[te]
                pa = np.clip(np.array(fa[key]["proba"]), EPS, 1); pb = np.clip(np.array(fb[key]["proba"]), EPS, 1)
                if metric == "balanced_accuracy":
                    d.append(balanced_accuracy_score(yt, pa.argmax(1)) - balanced_accuracy_score(yt, pb.argmax(1)))
                else:
                    d.append(log_loss(yt, pa / pa.sum(1, keepdims=True), labels=range(K))
                             - log_loss(yt, pb / pb.sum(1, keepdims=True), labels=range(K)))
                nte.append(len(te)); ntr.append(n - len(te))
            mean, t, p = nadeau_bengio(d, np.mean(ntr), np.mean(nte))
            tests["nadeau_bengio"].append(dict(a=a, b=b, metric=metric, mean_diff=mean, t=t, p=p, J=len(d)))
    for fam in ("mcnemar",):
        ps = [t["p"] for t in tests[fam]]
        adj = multipletests(ps, method="holm")[1]
        for t, q in zip(tests[fam], adj):
            t["p_holm"] = float(q)
    for metric in ("balanced_accuracy", "log_loss"):
        sel = [t for t in tests["nadeau_bengio"] if t["metric"] == metric]
        adj = multipletests([t["p"] for t in sel], method="holm")[1]
        for t, q in zip(sel, adj):
            t["p_holm"] = float(q)
    rd = os.path.join(HERE, "..", "results")
    json.dump(out, open(os.path.join(rd, f"summary_{cfg}.json"), "w"), indent=1)
    json.dump(tests, open(os.path.join(rd, f"tests_{cfg}.json"), "w"), indent=1)
    for m in models:
        r = out["models"][m]
        print(f"{cfg:12s} {m:4s} acc {r['accuracy']['mean']:.4f} [{r['accuracy']['min']:.4f}-{r['accuracy']['max']:.4f}] "
              f"bacc {r['balanced_accuracy']['mean']:.4f} auc {r['macro_auc']['mean']:.4f} ll {r['log_loss']['mean']:.4f} "
              f"brier {r['brier']['mean']:.4f} ece {r['ece']['mean']:.4f} err {r['errors_per_repeat']}")


if __name__ == "__main__":
    main(sys.argv[1:])
