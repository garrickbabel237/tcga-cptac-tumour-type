"""Metrics for the CPTAC external evaluation and the out-of-scope (open-set) analysis."""
import json, os, itertools
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, confusion_matrix
from statsmodels.stats.multitest import multipletests
from common import load, CLASSES, ORGAN
from evaluate import clopper_pearson, exact_mcnemar, brier, ece

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
E = json.load(open(os.path.join(RES, "external_main.json")))
Xe, ye, _, se, _ = load("cptac")
K = len(CLASSES); ins = ye >= 0; yi = ye[ins]
present = sorted(set(yi))
rng = np.random.default_rng(0)
out = dict(n_in_scope=int(ins.sum()), present_classes=[CLASSES[k] for k in present],
           n_out_of_scope=int((se.label == "out_of_scope").sum()), models={})
for m, d in E["models"].items():
    P = np.array(d["proba"]); Pi = P[ins]; pred = Pi.argmax(1)
    Pc = np.clip(Pi, 1e-15, 1); Pc /= Pc.sum(1, keepdims=True)
    organ_ok = np.array([ORGAN[CLASSES[a]] == ORGAN[CLASSES[b]] for a, b in zip(pred, yi)])
    rec = {CLASSES[k]: float((pred[yi == k] == k).mean()) for k in present}
    acc = accuracy_score(yi, pred); k_ok = int((pred == yi).sum())
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(yi), len(yi))
        bs.append(np.mean([(pred[i][yi[i] == k] == k).mean() for k in present]))
    conf = Pi.max(1)
    r = dict(best=d["best"], accuracy=acc, accuracy_cp95=clopper_pearson(k_ok, len(yi)), errors=int(len(yi) - k_ok),
             balanced_accuracy=float(np.mean(list(rec.values()))), balanced_accuracy_boot95=np.percentile(bs, [2.5, 97.5]).tolist(),
             organ_accuracy=float(organ_ok.mean()), organ_errors=int((~organ_ok).sum()),
             log_loss=log_loss(yi, Pc, labels=range(K)), brier=brier(yi, Pi), ece=ece(yi, Pi), recall=rec,
             confusion=confusion_matrix(yi, pred, labels=range(K)).tolist(),
             share_above_099=float((conf > 0.99).mean()), errors_above_099=int(((pred != yi) & (conf > 0.99)).sum()))
    # open set: out-of-scope tumours
    oos = (se.label == "out_of_scope").values
    co = P[oos].max(1)
    r["oos_max_prob_median"] = float(np.median(co)); r["oos_share_above_09"] = float((co > 0.9).mean())
    r["inscope_correct_share_above_09"] = float((conf[pred == yi] > 0.9).mean())
    # AUROC for separating in-scope correct predictions from out-of-scope tumours by max probability
    from sklearn.metrics import roc_auc_score
    r["oos_auroc_maxprob"] = float(roc_auc_score(np.r_[np.ones(ins.sum()), np.zeros(oos.sum())], np.r_[conf, co]))
    site = se.primary_site[oos].values
    r["oos_assigned"] = pd.crosstab(pd.Series(site, name="site"), pd.Series([CLASSES[k] for k in P[oos].argmax(1)], name="pred")).to_dict()
    if "proba_seeds" in d:
        r["seed_errors"] = [int((np.array(ps)[ins].argmax(1) != yi).sum()) for ps in d["proba_seeds"]]
    out["models"][m] = r
    print(f"{m:4s} acc {acc:.4f} CP {r['accuracy_cp95'][0]:.3f}-{r['accuracy_cp95'][1]:.3f} bacc {r['balanced_accuracy']:.4f} organ {r['organ_accuracy']:.4f} "
          f"ll {r['log_loss']:.3f} recall {({k: round(v, 3) for k, v in rec.items()})} oos>0.9 {r['oos_share_above_09']:.2f} auroc {r['oos_auroc_maxprob']:.3f}")
tests = []
ms = list(E["models"])
for a, b in itertools.combinations(ms, 2):
    ca = np.array(E["models"][a]["proba"])[ins].argmax(1) == yi
    cb = np.array(E["models"][b]["proba"])[ins].argmax(1) == yi
    bb, cc, p = exact_mcnemar(ca, cb); tests.append(dict(a=a, b=b, a_only_correct=bb, b_only_correct=cc, p=p))
for t, q in zip(tests, multipletests([t["p"] for t in tests], method="holm")[1]):
    t["p_holm"] = float(q)
out["mcnemar"] = tests
for t in tests:
    print(t)
# misclassified external cases
mis = []
for m in ms:
    P = np.array(E["models"][m]["proba"])
    for i in np.where(ins)[0]:
        if P[i].argmax() != ye[i]:
            mis.append(dict(model=m, participant=se.participant.iloc[i], true=CLASSES[ye[i]], pred=CLASSES[int(P[i].argmax())],
                            p_pred=float(P[i].max()), diagnosis=se.primary_diagnosis.iloc[i]))
out["misclassified"] = mis
json.dump(out, open(os.path.join(RES, "external_summary.json"), "w"), indent=1)
