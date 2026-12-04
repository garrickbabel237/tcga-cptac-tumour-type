"""TreeSHAP for the tuned XGBoost pipeline in every outer fold of every repeat.

For each outer fold the pipeline is re-fitted on the training fold with that fold's tuned
hyper-parameters (read from the nested-CV result file) and explained on the test fold.
Reports top-k frequency across folds, pairwise Jaccard overlap, and the share of total
|SHAP| carried by chrY genes and XIST.

usage: python shap_stability.py results/cv_main_xgb.json main
"""
import json, os, sys, itertools
import numpy as np
import shap
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier
from common import load, CLASSES
from nested_cv import CONFIGS, pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
TOPK = 20


def main(path, config):
    cfg = CONFIGS[config]
    X, y, groups, s, g = load()
    excl = (g.is_chrY | g.is_xist).values
    res = [r for r in json.load(open(path))["results"] if r["model"] == "xgb"]
    best = {(r["rep"], r["fold"]): r["best"] for r in res}
    reps = sorted({r["rep"] for r in res})
    fold_imp, fold_cls_imp, shares = [], [], []
    for rep in reps:
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
        for fold, (tr, te) in enumerate(outer.split(X, y, groups)):
            p = pipeline(cfg, XGBClassifier(n_estimators=100, tree_method="hist", max_bin=64, subsample=0.8,
                                            colsample_bytree=0.3, n_jobs=2, random_state=0,
                                            eval_metric="mlogloss"), excl)
            p.set_params(**best[(rep, fold)])
            p.fit(X[tr], y[tr])
            Z = X[te]
            for name, step in p.steps[:-1]:
                Z = step.transform(Z)
            sv = shap.TreeExplainer(p.named_steps["clf"]).shap_values(Z)  # (n, f, K)
            sv = np.asarray(sv)
            if sv.ndim == 3 and sv.shape[0] == len(CLASSES) and sv.shape[-1] != len(CLASSES):
                sv = np.transpose(sv, (1, 2, 0))
            idx = p.named_steps["filter"].idx_
            imp = np.zeros(X.shape[1]); imp[idx] = np.abs(sv).sum(2).mean(0)
            cls_imp = np.zeros((len(CLASSES), X.shape[1]))
            for k in range(len(CLASSES)):
                cls_imp[k, idx] = np.abs(sv[:, :, k]).mean(0)
            fold_imp.append(imp); fold_cls_imp.append(cls_imp)
            tot = imp.sum()
            shares.append(dict(rep=rep, fold=fold, chrY=float(imp[g.is_chrY.values].sum() / tot),
                               xist=float(imp[g.is_xist.values].sum() / tot),
                               chrY_in_filter=int(g.is_chrY.values[idx].sum()),
                               xist_in_filter=bool(g.is_xist.values[idx].any())))
            print(rep, fold, shares[-1])
    fold_imp = np.array(fold_imp)
    tops = [set(np.argsort(-f)[:TOPK]) for f in fold_imp]
    freq = np.zeros(X.shape[1])
    for t in tops:
        freq[list(t)] += 1
    jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(tops, 2)]
    mean_imp = fold_imp.mean(0); order = np.argsort(-mean_imp)[:30]
    cls_mean = np.array(fold_cls_imp).mean(0)
    out = dict(config=config, n_folds=len(tops), topk=TOPK,
               jaccard_mean=float(np.mean(jac)), jaccard_min=float(np.min(jac)), jaccard_max=float(np.max(jac)),
               n_genes_ever_topk=int((freq > 0).sum()), n_genes_always_topk=int((freq == len(tops)).sum()),
               share_chrY_mean=float(np.mean([x["chrY"] for x in shares])),
               share_chrY_range=[float(min(x["chrY"] for x in shares)), float(max(x["chrY"] for x in shares))],
               share_xist_mean=float(np.mean([x["xist"] for x in shares])),
               share_xist_range=[float(min(x["xist"] for x in shares)), float(max(x["xist"] for x in shares))],
               folds=shares,
               top_genes=[dict(gene_id=g.gene_id.iloc[i], gene_name=g.gene_name.iloc[i], gene_type=g.gene_type.iloc[i],
                               chrom=g.chrom.iloc[i], mean_abs_shap=float(mean_imp[i]),
                               sd_abs_shap=float(fold_imp[:, i].std(ddof=1)),
                               topk_frequency=int(freq[i]),
                               dominant_class=CLASSES[int(cls_mean[:, i].argmax())]) for i in order],
               top_by_class={c: [dict(gene_name=g.gene_name.iloc[i], chrom=g.chrom.iloc[i],
                                      mean_abs_shap=float(cls_mean[k, i]))
                                 for i in np.argsort(-cls_mean[k])[:10]] for k, c in enumerate(CLASSES)})
    json.dump(out, open(os.path.join(HERE, "..", "results", f"shap_{config}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("folds", "top_genes", "top_by_class")}, indent=1))
    for t in out["top_genes"][:20]:
        print(t["gene_name"], t["chrom"], t["gene_type"], round(t["mean_abs_shap"], 3), t["topk_frequency"], t["dominant_class"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
