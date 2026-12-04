"""Generate LaTeX macros and tables from result files (six-project analysis), so no number is typed by hand."""
import json, os
from collections import Counter
import numpy as np
from common import CLASSES, ORGAN, load

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results"); OUT = os.path.join(HERE, "..", "paper", "generated")
os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(os.path.join(RES, f)))
S, T, F, TH, PCA = J("summary_main.json"), J("tests_main.json"), J("cohort_flow.json"), J("thesis_matrix.json"), J("pca.json")
EX, AB, SH, SH0, CB = J("external_summary.json"), J("ablations.json"), J("shap_main.json"), J("shap_no_sexgenes.json"), J("calibration_bins.json")
NAME = {"lr": "LR", "svm": "SVM", "xgb": "XGB", "mlp": "MLP"}
LONG = {"lr": "Logistic regression", "svm": "Support vector machine", "xgb": "XGBoost", "mlp": "Multilayer perceptron"}
M = ["lr", "svm", "xgb", "mlp"]
mac = []
c = lambda x: f"{x:,}".replace(",", "{,}")
pct = lambda x, k=1: f"{100 * x:.{k}f}"
def d(name, val): mac.append(f"\\newcommand{{\\{name}}}{{{val}}}")
def pv(p):
    if p >= 0.995: return "1.00"
    if p < 0.001: return "$<$0.001"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"

# ---------- cohort ----------
st = F["tcga_by_sample_type"]
d("Tfiles", c(F["tcga_files"])); d("Tparts", c(F["tcga_participants"])); d("Tnonprim", c(F["tcga_files"] - F["tcga_primary_files"]))
d("Tnormal", c(st.get("Solid Tissue Normal", 0))); d("Trecur", c(st.get("Recurrent Tumor", 0))); d("Tmet", c(st.get("Metastatic", 0)))
d("Tprimfiles", c(F["tcga_primary_files"])); d("Textra", c(F["tcga_extra_aliquots"])); d("Nanalysed", c(F["analysed"]))
for cl in CLASSES:
    d("N" + cl, c(F["analysed_by_class"][cl]))
lc = F["cptac_label_counts"]
d("Cfiles", c(F["cptac_files"])); d("Cprimfiles", c(F["cptac_primary_files"])); d("Cparts", c(F["cptac_selected"]))
d("Cext", c(lc["BRCA"] + lc["GBM"] + lc["LUAD"] + lc["LUSC"])); d("Coos", c(lc["out_of_scope"])); d("Cexcl", lc.get("excluded", 0))
for cl in ["BRCA", "GBM", "LUAD", "LUSC"]:
    d("C" + cl, c(lc[cl]))
d("SexConc", pct(F["sex_concordance"])); d("SexRecN", c(F["sex_recorded_n"])); d("SexDisc", F["sex_discordant"])
sx = F["sex_tcga"]
for p in ["BRCA", "GBM", "LGG", "LUAD", "LUSC", "PRAD"]:
    d("Male" + p, c(sx["male"][f"TCGA-{p}"])); d("Female" + p, c(sx["female"][f"TCGA-{p}"]))
d("Ngenes", c(TH["n_genes"])); d("Npc", c(TH["n_protein_coding"])); d("Nlnc", c(TH["n_lncRNA"])); d("NchrY", TH["n_chrY"])
d("ThFiles", c(TH["files"])); d("ThParts", c(TH["participants"])); d("ThNormal", c(TH["normal"]))
d("ThOther", c(TH["recurrent_or_metastatic"])); d("ThPaired", c(TH["normal_with_own_primary"])); d("ThRepeated", c(TH["files"] - TH["participants"]))
d("PCone", pct(PCA["pc1"])); d("PCtwo", pct(PCA["pc2"]))

# ---------- internal results ----------
X, y, groups, s, g = load(); n = len(y)
R = J("cv_main_lr-svm-xgb-mlp.json")["results"]
P = {}
for r in R:
    P.setdefault(r["model"], {}).setdefault(r["rep"], np.zeros((n, 6)))[r["test_idx"]] = np.array(r["proba"])
organ_err = {m: [int(sum(ORGAN[CLASSES[a]] != ORGAN[CLASSES[b]] for a, b in zip(P[m][k].argmax(1), y))) for k in range(3)] for m in M}
for m in M:
    r = S["models"][m]; k = NAME[m]
    d("Acc" + k, pct(r["accuracy"]["mean"], 1)); d("Bacc" + k, pct(r["balanced_accuracy"]["mean"], 1))
    d("LL" + k, f"{r['log_loss']['mean']:.3f}"); d("Brier" + k, f"{r['brier']['mean']:.3f}"); d("ECE" + k, f"{r['ece']['mean']:.3f}")
    e = r["errors_per_repeat"]; d("ErrMin" + k, min(e)); d("ErrMax" + k, max(e))
    d("OrgErrMax" + k, max(organ_err[m]))
accs = [S["models"][m]["accuracy"]["mean"] for m in M]; baccs = [S["models"][m]["balanced_accuracy"]["mean"] for m in M]
d("AccLow", pct(min(accs), 1)); d("AccHigh", pct(max(accs), 1)); d("BaccLow", pct(min(baccs), 1)); d("BaccHigh", pct(max(baccs), 1))
errs = [x for m in M for x in S["models"][m]["errors_per_repeat"]]; d("ErrAllMin", min(errs)); d("ErrAllMax", max(errs))
oe = [x for m in M for x in organ_err[m]]; d("OrgErrMin", min(oe)); d("OrgErrMax", max(oe))
d("OrgAccLow", pct(1 - max(oe) / n, 1)); d("OrgAccHigh", pct(1 - min(oe) / n, 1))
within = [1 - organ_err[m][k] / S["models"][m]["errors_per_repeat"][k] for m in M for k in range(3)]
d("WithinShareLow", pct(min(within), 0))
C = {m: np.array(S["models"][m]["confusion_all_repeats"]) for m in M}
lung = [C[m][3, 4] + C[m][4, 3] for m in M]; glio = [C[m][1, 2] + C[m][2, 1] for m in M]
tot = [C[m].sum() - np.trace(C[m]) for m in M]
d("LungShareLow", pct(min(l / t for l, t in zip(lung, tot)), 0)); d("LungShareHigh", pct(max(l / t for l, t in zip(lung, tot)), 0))
d("GlioShareLow", pct(min(l / t for l, t in zip(glio, tot)), 0)); d("GlioShareHigh", pct(max(l / t for l, t in zip(glio, tot)), 0))
rec = {cl: [S["models"][m]["rep0"]["recall"][cl] for m in M] for cl in CLASSES}
for cl in CLASSES:
    d("RecLow" + cl, pct(min(rec[cl]), 1)); d("RecHigh" + cl, pct(max(rec[cl]), 1))
ms = S["models"]["mlp"]["seed_errors_per_repeat"]; allseed = [x for v in ms.values() for x in v]
d("MLPseedMin", min(allseed)); d("MLPseedMax", max(allseed))
d("MLPseedRange", max(max(ms[k][r] for k in ms) - min(ms[k][r] for k in ms) for r in range(3)))
d("MLPavgMin", min(S["models"]["mlp"]["errors_per_repeat"])); d("MLPavgMax", max(S["models"]["mlp"]["errors_per_repeat"]))
bp = {m: Counter(tuple(sorted((kk, vv) for kk, vv in b.items() if kk.startswith("clf"))) for b in S["models"][m]["best_params"]) for m in M}
d("SVMlinear", sum(v for kk, v in bp["svm"].items() if ("clf__kernel", "linear") in kk))
d("McMinP", pv(min(t["p_holm"] for t in T["mcnemar"]))); d("McMinPraw", pv(min(t["p"] for t in T["mcnemar"])))
d("NBMinP", pv(min(t["p_holm"] for t in T["nadeau_bengio"])))
d("NBMinPraw", pv(min(t["p"] for t in T["nadeau_bengio"])))
d("MaxDisc", max(t["a_only_correct"] + t["b_only_correct"] for t in T["mcnemar"]))
sh99 = [CB[m]["share_above_099"] for m in M]; d("HiConfMin", pct(min(sh99))); d("HiConfMax", pct(max(sh99)))
d("HiConfErr", sum(CB[m]["errors"] - CB[m]["errors_below_099"] for m in M))

# ---------- external ----------
ex = EX["models"]
for m in M:
    k = NAME[m]; r = ex[m]
    d("ExAcc" + k, pct(r["accuracy"], 1)); d("ExCP" + k, f"{pct(r['accuracy_cp95'][0], 1)}--{pct(r['accuracy_cp95'][1], 1)}")
    d("ExBacc" + k, pct(r["balanced_accuracy"], 1)); d("ExOrg" + k, pct(r["organ_accuracy"], 1)); d("ExOrgErr" + k, r["organ_errors"])
    d("ExErr" + k, r["errors"]); d("ExLL" + k, f"{r['log_loss']:.3f}")
    d("ExOOS" + k, pct(r["oos_share_above_09"], 0)); d("ExAUROC" + k, f"{r['oos_auroc_maxprob']:.2f}")
    for cl in EX["present_classes"]:
        d("ExRec" + cl + k, pct(r["recall"][cl], 1))
exa = [ex[m]["accuracy"] for m in M]; d("ExAccLow", pct(min(exa), 1)); d("ExAccHigh", pct(max(exa), 1))
exo = [ex[m]["organ_accuracy"] for m in M]; d("ExOrgLow", pct(min(exo), 1)); d("ExOrgHigh", pct(max(exo), 1))
d("ExMcMinP", pv(min(t["p_holm"] for t in EX["mcnemar"])))
d("ExMcMaxXGB", pv(max(t["p_holm"] for t in EX["mcnemar"] if "xgb" in (t["a"], t["b"]))))
for t in EX["mcnemar"]:
    if "xgb" in (t["a"], t["b"]):
        other = t["b"] if t["a"] == "xgb" else t["a"]
        xw, ow = (t["a_only_correct"], t["b_only_correct"]) if t["a"] == "xgb" else (t["b_only_correct"], t["a_only_correct"])
        d("ExXgbVs" + NAME[other], f"{xw} versus {ow}")
for t in EX["mcnemar"]:
    d("ExMcP" + NAME[t["a"]] + NAME[t["b"]], pv(t["p_holm"])); d("ExMcD" + NAME[t["a"]] + NAME[t["b"]], f"{t['a_only_correct']} versus {t['b_only_correct']}")
oosv = [ex[m]["oos_share_above_09"] for m in M]; d("ExOOSLow", pct(min(oosv), 0)); d("ExOOSHigh", pct(max(oosv), 0))
au = [ex[m]["oos_auroc_maxprob"] for m in M]; d("ExAUROCLow", f"{min(au):.2f}"); d("ExAUROCHigh", f"{max(au):.2f}")
if "seed_errors" in ex["mlp"]:
    d("ExMLPseedMin", min(ex["mlp"]["seed_errors"])); d("ExMLPseedMax", max(ex["mlp"]["seed_errors"]))

OV = J("overlap_check.json")
d("OvIDs", OV["cptac_ids_with_tcga_form"]); d("OvCptacMax", f"{OV['cptac_nn_corr_max']:.3f}"); d("OvTcgaMax", f"{OV['tcga_nn_corr_max']:.3f}")
d("OvTcgaMedian", f"{OV['tcga_nn_corr_median']:.3f}"); d("OvAbove", OV["cptac_above_tcga_max"])
AL = os.path.join(RES, "cptac_alias_check.json")
if os.path.exists(AL):
    al = json.load(open(AL))
    d("OvMetaText", f"Finally, a search of the full GDC case records of all {c(al['n_cases'])} CPTAC cases found "
      + ("no TCGA identifier or alias." if al["n_tcga"] == 0 else f"{al['n_tcga']} cases mentioning TCGA, which were excluded."))
else:
    d("OvMetaText", "")
# ---------- SHAP ----------
d("ShapChrY", pct(SH["share_chrY_mean"])); d("ShapChrYlo", pct(SH["share_chrY_range"][0])); d("ShapChrYhi", pct(SH["share_chrY_range"][1]))
d("ShapXist", pct(SH["share_xist_mean"], 2))
d("ShapJac", f"{SH['jaccard_mean']:.2f}"); d("ShapJacMin", f"{SH['jaccard_min']:.2f}"); d("ShapJacMax", f"{SH['jaccard_max']:.2f}")
d("ShapEver", SH["n_genes_ever_topk"]); d("ShapAlways", SH["n_genes_always_topk"]); d("ShapFolds", SH["n_folds"])
d("ShapAlwaysList", ", ".join(f"\\textit{{{x['gene_name']}}}" for x in SH["top_genes"] if x["topk_frequency"] == SH["n_folds"]))
top20 = [x["gene_name"] for x in SH["top_genes"][:20]]; top20b = [x["gene_name"] for x in SH0["top_genes"][:20]]
d("ShapTopOverlap", len(set(top20) & set(top20b))); d("ShapLNC", sum(1 for x in SH["top_genes"][:20] if x["gene_type"] == "lncRNA"))

# ---------- ablations ----------
ab = {(r["config"], r["model"]): r for r in AB}
for cfg, nm in [("main", "Main"), ("no_sexgenes", "NoSex"), ("raw_tpm", "Raw"), ("no_scaling", "NoScale"), ("raw_noscale", "RawNoScale"),
                ("k100", "Khundred"), ("k20", "Ktwenty")]:
    for m in M:
        if (cfg, m) in ab:
            d("Ab" + nm + NAME[m], ab[(cfg, m)]["errors"])
EC = J("error_cases.json")
an = sum(v for k, v in EC["lgg_as_gbm_dx"].items() if "anaplastic" in k or k == "Not Reported")
meta = [r for r in EC["cross_organ"] if r["true"] == "BRCA"]
allmeta = all("Metaplastic" in r["diagnosis"] for r in meta)
txt = (f"Of the {EC['n']} participants misclassified by at least three of the four models in the first repeat, {EC['lung']} were confusions "
       f"between LUAD and LUSC ({EC['lusc_as_luad']} LUSC called LUAD, {EC['luad_as_lusc']} LUAD called LUSC) and {EC['glio']} between GBM and LGG. "
       f"LGG tumours called GBM had anaplastic (grade III) or unreported histology in {an} of {EC['lgg_as_gbm']} cases. ")
if meta and allmeta:
    txt += (f"All {len(meta)} breast tumours placed in another organ class were metaplastic carcinomas, a subtype with squamous or mesenchymal "
            "differentiation. ")
txt += ("One glioblastoma (TCGA-28-5218), recorded as glioblastoma without prior malignancy, was called breast cancer by three models; "
        "its glial genes were expressed well below the GBM median (\\textit{GFAP} and \\textit{OLIG2}) and it lacked epithelial gene expression, "
        "which suggests an atypical or low-tumour-content sample rather than a mislabelled one, although we could not verify this.")
d("ErrCaseText", txt)
tb = SH["top_by_class"]
parts = "; ".join(f"{cl}, " + ", ".join(f"\\textit{{{x['gene_name']}}}" for x in tb[cl][:4]) for cl in CLASSES)
stx = ("The four genes contributing most to each class output were: " + parts + ". "
       "These include surfactant genes and \\textit{NKX2-1} for LUAD, squamous-epithelial genes such as \\textit{TP63} and \\textit{KRT6A} for LUSC, "
       "kallikreins and \\textit{NKX3-1} for PRAD, and \\textit{GATA3} and \\textit{SCGB2A2} for BRCA; a contribution can reflect low as well as high expression. ")
if any(x["gene_name"] == "HBA1" for x in SH["top_genes"][:20]):
    stx += ("The haemoglobin gene \\textit{HBA1} ranked among the top genes and contributed mainly to the GBM output, which may reflect blood content of the "
            "specimens rather than tumour biology. ")
d("ShapTopText", stx)
open(os.path.join(OUT, "numbers.tex"), "w").write("\n".join(mac) + "\n")

# ---------- tables ----------
def write(name, L): open(os.path.join(OUT, name), "w").write("\n".join(L) + "\n")
L = ["\\begin{tabular}{lcccccc}", "\\toprule",
     "Model & Accuracy, \\% & Balanced acc., \\% & Errors per repeat & Cross-organ errors & Log loss & Brier score \\\\", "\\midrule"]
for m in M:
    r = S["models"][m]
    L.append(f"{LONG[m]} & {pct(r['accuracy']['mean'], 1)} ({pct(r['accuracy']['min'], 1)}--{pct(r['accuracy']['max'], 1)}) & "
             f"{pct(r['balanced_accuracy']['mean'], 1)} & {', '.join(map(str, r['errors_per_repeat']))} & {', '.join(map(str, organ_err[m]))} & "
             f"{r['log_loss']['mean']:.3f} & {r['brier']['mean']:.3f} \\\\")
write("tab_main.tex", L + ["\\bottomrule", "\\end{tabular}"])

L = ["\\begin{tabular}{l" + "c" * 7 + "}", "\\toprule", "Model & " + " & ".join(CLASSES) + " & Accuracy, 95\\% CI \\\\", "\\midrule"]
for m in M:
    r = S["models"][m]["rep0"]; lo, hi = S["models"][m]["rep0_accuracy_cp95"]
    L.append(f"{LONG[m]} & " + " & ".join(pct(r['recall'][cl], 1) for cl in CLASSES) + f" & {pct(lo, 1)}--{pct(hi, 1)} \\\\")
write("tab_recall.tex", L + ["\\bottomrule", "\\end{tabular}"])

mc = {(t["a"], t["b"]): t for t in T["mcnemar"]}; nb = {(t["a"], t["b"], t["metric"]): t for t in T["nadeau_bengio"]}
L = ["\\begin{tabular}{lcccccc}", "\\toprule",
     " & \\multicolumn{2}{c}{Exact McNemar (repeat 1)} & \\multicolumn{2}{c}{Corrected $t$, balanced acc.} & \\multicolumn{2}{c}{Corrected $t$, log loss} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
     "A vs B & A only / B only correct & $p_\\mathrm{Holm}$ & Mean diff. (A$-$B) & $p_\\mathrm{Holm}$ & Mean diff. (A$-$B) & $p_\\mathrm{Holm}$ \\\\", "\\midrule"]
for (a, b), t in mc.items():
    t1 = nb[(a, b, "balanced_accuracy")]; t2 = nb[(a, b, "log_loss")]
    L.append(f"{NAME[a]} vs {NAME[b]} & {t['a_only_correct']} / {t['b_only_correct']} & {pv(t['p_holm'])} & "
             f"{t1['mean_diff']:+.4f} & {pv(t1['p_holm'])} & {t2['mean_diff']:+.4f} & {pv(t2['p_holm'])} \\\\")
write("tab_tests.tex", L + ["\\bottomrule", "\\end{tabular}"])

pres = EX["present_classes"]
L = ["\\begin{tabular}{l" + "c" * (len(pres) + 4) + "}", "\\toprule",
     f" & & & \\multicolumn{{{len(pres)}}}{{c}}{{Recall, \\%}} & & \\\\", f"\\cmidrule(lr){{4-{3 + len(pres)}}}",
     "Model & Accuracy, \\% (95\\% CI) & Bal. acc., \\% & " + " & ".join(pres) + " & Organ acc., \\% & Log loss \\\\", "\\midrule"]
for m in M:
    r = ex[m]
    L.append(f"{LONG[m]} & {pct(r['accuracy'], 1)} ({pct(r['accuracy_cp95'][0], 1)}--{pct(r['accuracy_cp95'][1], 1)}) & {pct(r['balanced_accuracy'], 1)} & "
             + " & ".join(pct(r['recall'][p], 1) for p in pres) + f" & {pct(r['organ_accuracy'], 1)} & {r['log_loss']:.3f} \\\\")
write("tab_external.tex", L + ["\\bottomrule", "\\end{tabular}"])

ABL = [("main", "Reference (log$_2$ TPM, top 5,000 genes, standardised)"), ("no_sexgenes", "chrY genes and \\textit{XIST} excluded"),
       ("no_scaling", "No standardisation"), ("raw_tpm", "Untransformed TPM"), ("raw_noscale", "Untransformed TPM, no standardisation"),
       ("k100", "Top 100 genes"), ("k20", "Top 20 genes")]
L = ["\\begin{tabular}{lcccc}", "\\toprule", "Configuration & LR & SVM & XGBoost & MLP \\\\", "\\midrule"]
for cfg, lab in ABL:
    L.append(f"{lab} & " + " & ".join(f"{ab[(cfg, m)]['errors']} ({ab[(cfg, m)]['log_loss']:.3f})" if (cfg, m) in ab else "not run" for m in M) + " \\\\")
write("tab_ablation.tex", L + ["\\bottomrule", "\\end{tabular}"])

L = ["\\begin{tabular}{rlllcc}", "\\toprule", "Rank & Gene & Biotype & Chr. & Mean $|$SHAP$|$ (SD) & Top-20 in folds \\\\", "\\midrule"]
for i, x in enumerate(SH["top_genes"][:20], 1):
    gt = "lncRNA" if x["gene_type"] == "lncRNA" else "protein coding"
    L.append(f"{i} & \\textit{{{x['gene_name']}}} & {gt} & {x['chrom'].replace('chr', '')} & {x['mean_abs_shap']:.3f} ({x['sd_abs_shap']:.3f}) & {x['topk_frequency']}/{SH['n_folds']} \\\\")
write("tab_shap.tex", L + ["\\bottomrule", "\\end{tabular}"])
print(len(mac), "macros")
