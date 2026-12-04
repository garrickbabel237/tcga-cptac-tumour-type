"""Fig 1 (cohort flow, TCGA development and CPTAC external) and S1 Fig (descriptive PCA)."""
import json, os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from fig_style import plt, save, CLASS_COLOR, INK, INK2
from common import load, CLASSES, TopVariance

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures"); RES = os.path.join(HERE, "..", "results"); D = os.path.join(HERE, "..", "data")
os.makedirs(FIG, exist_ok=True)
X, y, groups, s, g = load("tcga")
q = pd.read_csv(os.path.join(D, "query_all_files.csv"))
se = pd.read_csv(os.path.join(D, "samples_cptac.csv"))
qt = q[q.program == "TCGA"]; qc = q[q.program == "CPTAC"]
prim_t = qt[qt.sample_type == "Primary Tumor"]; prim_c = qc[qc.sample_type == "Primary Tumor"]
flow = dict(
    tcga_files=len(qt), tcga_participants=int(qt.participant.nunique()),
    tcga_by_sample_type=qt.sample_type.value_counts().to_dict(),
    tcga_primary_files=len(prim_t), tcga_primary_participants=int(prim_t.participant.nunique()),
    tcga_extra_aliquots=int(len(prim_t) - prim_t.participant.nunique()),
    analysed=int(len(y)), analysed_by_class={c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
    cptac_files=len(qc), cptac_by_sample_type=qc.sample_type.value_counts().to_dict(),
    cptac_primary_files=len(prim_c), cptac_primary_participants=int(prim_c.drop_duplicates(["project", "participant"]).shape[0]),
    cptac_selected=int(len(se)), cptac_label_counts=se.label.value_counts().to_dict(),
    cptac_out_of_scope_sites=se[se.label == "out_of_scope"].primary_site.value_counts().to_dict(),
    sex_tcga=pd.crosstab(s.project, s.sex_inferred).to_dict(),
    sex_concordance=float((s.sex_recorded == s.sex_inferred)[s.sex_recorded.isin(["male", "female"])].mean()),
    sex_recorded_n=int(s.sex_recorded.isin(["male", "female"]).sum()),
    sex_discordant=int(((s.sex_recorded != s.sex_inferred) & s.sex_recorded.isin(["male", "female"])).sum()),
)
json.dump(flow, open(os.path.join(RES, "cohort_flow.json"), "w"), indent=1, default=int)
print(json.dumps(flow, indent=1, default=int))

# ---- Fig 1 ----
fig, ax = plt.subplots(figsize=(7.2, 4.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
def box(xc, yc, w, h, txt, fs=6.6):
    ax.add_patch(plt.Rectangle((xc - w / 2, yc - h / 2), w, h, fill=False, ec=INK2, lw=0.8))
    ax.text(xc, yc, txt, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.35)
def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, shrinkA=0, shrinkB=0))
st = flow["tcga_by_sample_type"]; c = flow["analysed_by_class"]; lc = flow["cptac_label_counts"]
nonprim = flow["tcga_files"] - flow["tcga_primary_files"]
ax.text(2.4, 9.75, "Development cohort (TCGA)", ha="center", fontsize=7.5, fontweight="bold", color=INK)
ax.text(7.6, 9.75, "External cohort (CPTAC)", ha="center", fontsize=7.5, fontweight="bold", color=INK)
box(2.4, 8.7, 4.6, 1.2, f"GDC open-access STAR-Counts files\nBRCA, GBM, LGG, LUAD, LUSC, PRAD\n{flow['tcga_files']:,} files, {flow['tcga_participants']:,} participants")
box(2.4, 6.6, 4.6, 1.0, f"Excluded, not primary tumour: {nonprim}\n(solid tissue normal {st.get('Solid Tissue Normal', 0)}, recurrent {st.get('Recurrent Tumor', 0)}, metastatic {st.get('Metastatic', 0)})")
box(2.4, 4.6, 4.6, 1.0, f"Excluded, additional primary-tumour file\nof the same participant: {flow['tcga_extra_aliquots']}")
box(2.4, 1.9, 4.6, 2.0, f"Analysed: {flow['analysed']:,} participants\n(one primary tumour each)\n\nBRCA {c['BRCA']} · GBM {c['GBM']} · LGG {c['LGG']}\nLUAD {c['LUAD']} · LUSC {c['LUSC']} · PRAD {c['PRAD']}")
for y0, y1 in [(8.1, 7.1), (6.1, 5.1), (4.1, 2.9)]:
    arrow(2.4, y0, 2.4, y1)
oos = lc.get("out_of_scope", 0)
box(7.6, 8.7, 4.6, 1.2, f"GDC open-access STAR-Counts files\nall CPTAC projects\n{flow['cptac_files']:,} files")
box(7.6, 6.6, 4.6, 1.0, f"Primary tumours ({flow['cptac_primary_files']:,} files; non-primary files excluded)\none per participant: {flow['cptac_selected']:,} participants")
box(6.35, 4.3, 2.1, 1.6, f"Out of scope\n(tumour types not\nin the training set)\n{oos:,}", fs=6.2)
box(8.85, 4.3, 2.1, 1.6, f"Excluded: brain tumour\nother than GBM, or\nunmatched histology\n{lc.get('excluded', 0)}", fs=6.2)
box(7.6, 1.9, 4.6, 2.0, f"External test set: {lc['BRCA'] + lc['GBM'] + lc['LUAD'] + lc['LUSC']} participants\n\nBRCA {lc['BRCA']} · GBM {lc['GBM']}\nLUAD {lc['LUAD']} · LUSC {lc['LUSC']}\n(no LGG or PRAD in CPTAC)")
arrow(7.6, 8.1, 7.6, 7.1); arrow(7.6, 6.1, 7.6, 2.9); arrow(7.0, 6.1, 6.35, 5.1); arrow(8.2, 6.1, 8.85, 5.1)
save(fig, os.path.join(FIG, "Fig1"))

# ---- S1 Fig: PCA ----
Z = StandardScaler().fit_transform(TopVariance(5000).fit_transform(X))
pca = PCA(2, random_state=0).fit(Z); pc = pca.transform(Z)
fig, ax = plt.subplots(figsize=(4.4, 3.8))
for i, cl in enumerate(CLASSES):
    k = y == i
    ax.scatter(pc[k, 0], pc[k, 1], s=6, c=CLASS_COLOR[cl], edgecolors="white", linewidths=0.2, label=f"{cl} (n={k.sum()})")
ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}% of variance)")
ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}% of variance)")
ax.legend(loc="best", fontsize=6.5, markerscale=1.8)
save(fig, os.path.join(FIG, "S1_Fig"))
json.dump(dict(pc1=float(pca.explained_variance_ratio_[0]), pc2=float(pca.explained_variance_ratio_[1])), open(os.path.join(RES, "pca.json"), "w"))
