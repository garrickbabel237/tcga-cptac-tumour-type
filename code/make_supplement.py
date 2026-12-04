"""S1 Table (selected hyperparameters per fold) and S1 Data (sample-level CSV files)."""
import json, os
import numpy as np
import pandas as pd
from common import load, CLASSES

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results"); OUT = os.path.join(HERE, "..", "paper", "generated")
SD = os.path.join(HERE, "..", "supporting", "S1_Data"); os.makedirs(SD, exist_ok=True)
X, y, groups, s, g = load(); n = len(y)
res = json.load(open(os.path.join(RES, "cv_main_lr-svm-xgb-mlp.json")))["results"]

NAME = {"lr": "Logistic regression", "svm": "SVM", "xgb": "XGBoost", "mlp": "MLP"}
def fmtp(m, b):
    if m == "lr": return f"$C={b['clf__C']}$"
    if m == "svm": return f"{b['clf__kernel']}, $C={b['clf__C']}$"
    if m == "xgb": return f"depth {b['clf__max_depth']}, rate {b['clf__learning_rate']}"
    h = b["clf__hidden_layer_sizes"]; h = "--".join(map(str, h)) if isinstance(h, (list, tuple)) else str(h)
    return f"{h}, $\\alpha={b['clf__alpha']}$"
rows = {}
for r in sorted(res, key=lambda r: (r["rep"], r["fold"])):
    rows.setdefault((r["rep"], r["fold"]), {})[r["model"]] = fmtp(r["model"], r["best"])
L = ["\\begin{tabular}{cclllll}", "\\toprule", "Repeat & Fold & Logistic regression & SVM & XGBoost & MLP (hidden units, L2) \\\\", "\\midrule"]
for (rep, fold), v in rows.items():
    L.append(f"{rep + 1} & {fold + 1} & {v['lr']} & {v['svm']} & {v['xgb']} & {v['mlp']} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "tab_params.tex"), "w").write("\n".join(L) + "\n")

# S1 Data
samp = s[["participant", "sample_id", "file_id", "file_name", "project", "primary_diagnosis", "sex_inferred", "sex_recorded"]].copy()
samp["class"] = [CLASSES[i] for i in y]
samp.to_csv(os.path.join(SD, "analysed_participants.csv"), index=False)
se = pd.read_csv(os.path.join(HERE, "..", "data", "samples_cptac.csv"))
se[["participant", "sample_id", "file_id", "file_name", "project", "primary_site", "primary_diagnosis", "label", "sex_inferred"]].to_csv(os.path.join(SD, "cptac_participants.csv"), index=False)
E = json.load(open(os.path.join(RES, "external_main.json")))
ext = se[["participant", "label", "primary_site"]].copy()
for m, dd in E["models"].items():
    P = np.array(dd["proba"])
    for k, cl in enumerate(CLASSES):
        ext[f"{m}_p_{cl}"] = P[:, k].round(6)
ext.to_csv(os.path.join(SD, "external_probabilities.csv"), index=False)
recs = []
for r in res:
    P = np.array(r["proba"])
    for i, idx in enumerate(r["test_idx"]):
        recs.append(dict(model=r["model"], repeat=r["rep"] + 1, outer_fold=r["fold"] + 1, sample=s.sample_id.iloc[idx],
                         true_class=CLASSES[y[idx]], **{f"p_{c}": round(float(P[i, k]), 6) for k, c in enumerate(CLASSES)}))
pd.DataFrame(recs).to_csv(os.path.join(SD, "oof_probabilities_main.csv"), index=False)
print("supplement written", len(recs))
