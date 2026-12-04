"""Consensus errors (wrong by >=3 of 4 models, first internal repeat) and their recorded diagnoses -> results/error_cases.json"""
import json, os
import numpy as np
import pandas as pd
from common import load, CLASSES

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
X, y, g, s, gn = load(); n = len(y)
R = json.load(open(os.path.join(RES, "cv_main_lr-svm-xgb-mlp.json")))["results"]
P = {}
for r in R:
    if r["rep"] == 0:
        P.setdefault(r["model"], np.zeros((n, 6)))[r["test_idx"]] = np.array(r["proba"])
pred = {m: P[m].argmax(1) for m in P}
wrong = sum((pred[m] != y).astype(int) for m in P)
k = wrong >= 3
avgP = np.mean([P[m] for m in P], 0)
df = pd.DataFrame(dict(participant=s.participant, sample=s.sample_id, true=[CLASSES[i] for i in y],
                       pred=[CLASSES[i] for i in avgP.argmax(1)], n_models_wrong=wrong,
                       diagnosis=s.primary_diagnosis.fillna("Not reported"), sex=s.sex_inferred))[k]
df.to_csv(os.path.join(RES, "consensus_errors.csv"), index=False)
pair = lambda a, b: int(((df.true == a) & (df.pred == b)).sum())
out = dict(n=int(k.sum()), lung=pair("LUAD", "LUSC") + pair("LUSC", "LUAD"), luad_as_lusc=pair("LUAD", "LUSC"), lusc_as_luad=pair("LUSC", "LUAD"),
           glio=pair("GBM", "LGG") + pair("LGG", "GBM"), gbm_as_lgg=pair("GBM", "LGG"), lgg_as_gbm=pair("LGG", "GBM"),
           lgg_as_gbm_dx=df[(df.true == "LGG") & (df.pred == "GBM")].diagnosis.value_counts().to_dict(),
           cross_organ=df[[a[:2] != b[:2] and {a, b} not in ({"GBM", "LGG"}, {"LUAD", "LUSC"}) for a, b in zip(df.true, df.pred)]].to_dict("records"),
           lusc_as_luad_dx=df[(df.true == "LUSC") & (df.pred == "LUAD")].diagnosis.value_counts().to_dict(),
           luad_as_lusc_dx=df[(df.true == "LUAD") & (df.pred == "LUSC")].diagnosis.value_counts().to_dict())
json.dump(out, open(os.path.join(RES, "error_cases.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
