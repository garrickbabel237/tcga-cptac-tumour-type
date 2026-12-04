"""Labels for the CPTAC cohort and expression-inferred sex for both cohorts.

CPTAC tumours are mapped to the TCGA project classes only when site and histology match:
breast carcinoma -> BRCA; lung adenocarcinoma -> LUAD; lung squamous cell carcinoma -> LUSC;
glioblastoma or gliosarcoma -> GBM. Other brain tumours (grade not recorded) are excluded.
All other CPTAC tumours are kept as 'out of scope' for the open-set analysis.
Sex is inferred from XIST and five Y-chromosome genes (expression-based, not recorded sex).
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "data")
g = pd.read_csv(os.path.join(D, "genes_annotated.csv"))
YG = ["RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY"]
iy = [g.index[g.gene_name == x][0] for x in YG]; ix = g.index[g.gene_name == "XIST"][0]


def infer_sex(X):
    ysc = X[:, iy].astype(np.float32).mean(1); xsc = X[:, ix].astype(np.float32)
    # bimodal mean log2(TPM+1) of five Y genes; threshold 1.5 chosen against recorded sex (BRCA, GBM, LUAD, PRAD)
    sex = np.where(ysc > 1.5, "male", "female")
    return sex, ysc, xsc


def cptac_label(r):
    site, dx = r.primary_site, str(r.primary_diagnosis)
    if site == "Breast":
        return "BRCA" if "Squamous" not in dx else "excluded"
    if site == "Bronchus and lung":
        return "LUAD" if dx.startswith("Adenocarcinoma") else ("LUSC" if dx.startswith("Squamous") else "excluded")
    if site == "Brain":
        return "GBM" if dx in ("Glioblastoma", "Gliosarcoma") else "excluded"
    return "out_of_scope"


for cohort in ("tcga", "cptac"):
    s = pd.read_csv(os.path.join(D, f"samples_{cohort}.csv"))
    X = np.load(os.path.join(D, f"X_{cohort}.npy"), mmap_mode="r")
    s["sex_inferred"], s["y_score"], s["xist"] = infer_sex(np.asarray(X))
    if cohort == "cptac":
        s["label"] = s.apply(cptac_label, axis=1)
        s["organ_group"] = s.primary_site.where(s.label == "out_of_scope", s.label)
    else:
        rec = pd.read_csv(os.path.join(D, "clinical_cases.csv"))  # GDC clinical export (BRCA, GBM, LUAD, PRAD)
        s = s.merge(rec.rename(columns={"cases.submitter_id": "participant", "demographic.gender": "sex_recorded"})[["participant", "sex_recorded"]],
                    on="participant", how="left")
        k = s.sex_recorded.isin(["male", "female"])
        print("concordance recorded vs inferred (4 original projects):",
              f"{(s.sex_recorded[k] == s.sex_inferred[k]).mean():.4f} of {k.sum()}",
              "discordant:", int((s.sex_recorded[k] != s.sex_inferred[k]).sum()))
    s.to_csv(os.path.join(D, f"samples_{cohort}.csv"), index=False)
    print(cohort, pd.crosstab(s["label"] if cohort == "cptac" else s.project, s.sex_inferred).to_string(), sep="\n")
