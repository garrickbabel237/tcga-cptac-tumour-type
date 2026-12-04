"""Figures 2-5 and supporting figures from saved results."""
import json, os, glob
import numpy as np
from sklearn.metrics import log_loss, balanced_accuracy_score, confusion_matrix
from fig_style import plt, save, MODEL_LABEL, MODEL_COLOR, CLASS_COLOR, INK, INK2, CAT
from common import load, CLASSES

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results"); FIG = os.path.join(HERE, "..", "figures")
X, y, groups, s, g = load(); n = len(y); K = len(CLASSES)
MODELS = ["lr", "svm", "xgb", "mlp"]
main = json.load(open(os.path.join(RES, "cv_main_lr-svm-xgb-mlp.json")))["results"]
summ = json.load(open(os.path.join(RES, "summary_main.json")))


def oof(res, model, rep=0, seed=None):
    P = np.full((n, K), np.nan)
    for r in res:
        if r["model"] == model and r["rep"] == rep:
            P[r["test_idx"]] = np.array(r["proba"] if seed is None else r["proba_seeds"][seed])
    return P


# ---- Fig 2: per-fold balanced accuracy and log loss (15 outer folds per model) ----
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
for j, (metric, lab) in enumerate([("bacc", "A  Balanced accuracy, per fold"), ("ll", "B  Log loss, per fold")]):
    ax = axes[j]
    for i, m in enumerate(MODELS):
        v = []
        for r in main:
            if r["model"] != m:
                continue
            yt = y[r["test_idx"]]; P = np.clip(np.array(r["proba"]), 1e-15, 1); P /= P.sum(1, keepdims=True)
            v.append(balanced_accuracy_score(yt, P.argmax(1)) if metric == "bacc" else log_loss(yt, P, labels=range(K)))
        jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
        ax.scatter(i + jit, v, s=12, c=MODEL_COLOR[m], edgecolors="white", linewidths=0.4, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [np.mean(v)] * 2, color=INK, lw=1.2, zorder=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(["LR", "SVM", "XGB", "MLP"]); ax.set_title(lab, loc="left")
    ax.grid(axis="x", visible=False)
ax = axes[2]
mr = summ["models"]["mlp"]
seed_err = np.array([mr["seed_errors_per_repeat"][str(k)] for k in range(5)])  # seeds x repeats
for rep in range(3):
    ax.scatter(np.full(5, rep) + np.linspace(-0.2, 0.2, 5), seed_err[:, rep], s=14, c=MODEL_COLOR["mlp"],
               edgecolors="white", linewidths=0.4, zorder=3, label="single MLP run" if rep == 0 else None)
    ax.scatter([rep], [summ["models"]["mlp"]["errors_per_repeat"][rep]], marker="D", s=22, c=INK, zorder=4,
               label="5-run average" if rep == 0 else None)
ax.set_xticks(range(3)); ax.set_xticklabels([f"Repeat {r + 1}" for r in range(3)])
ax.set_ylabel(f"Errors among {n:,} participants"); ax.set_title("C  MLP run-to-run variation", loc="left")
ax.set_ylim(0, seed_err.max() + 2); ax.legend(loc="lower right", fontsize=6.5); ax.grid(axis="x", visible=False)
fig.tight_layout(); save(fig, os.path.join(FIG, "Fig3"))

# ---- Fig 3: calibration (top-label reliability, repeat 1, all participants) ----
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=True)
edges = np.array([0, 0.7, 0.9, 0.99, 1.0]); hiconf = {}
for ax, m in zip(axes, MODELS):
    P = oof(main, m); conf = P.max(1); acc = (P.argmax(1) == y)
    hiconf[m] = dict(share_above_099=float((conf > 0.99).mean()), errors_below_099=int((~acc & (conf <= 0.99)).sum()), errors=int((~acc).sum()))
    xs, ys, cnt = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (conf > lo) & (conf <= hi)
        if k.sum():
            xs.append(conf[k].mean()); ys.append(acc[k].mean()); cnt.append(k.sum())
    ax.plot([0.4, 1], [0.4, 1], color=INK2, lw=0.8, ls="--")
    ax.plot(xs, ys, color=MODEL_COLOR[m], marker="o", ms=4)
    for a, b, c in zip(xs, ys, cnt):
        if a > 0.99:
            continue
        ax.annotate(f"n={c}", (a, b), textcoords="offset points", xytext=(-4, 5), ha="right", fontsize=5.5, color=INK2)
    k99 = int((conf > 0.99).sum())
    ax.text(0.98, 0.04, f"probability > 0.99:\nn={k99} ({100 * k99 / n:.1f}%), all correct" if acc[conf > 0.99].all() else f"probability > 0.99: n={k99}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8, color=INK2)
    ax.set_title(f"{MODEL_LABEL[m]}\nECE {summ['models'][m]['ece']['mean']:.3f}", loc="left", fontsize=7.5); ax.set_xlim(0.4, 1.03); ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel("Predicted probability\nof the predicted class")
axes[0].set_ylabel("Observed accuracy")
json.dump(hiconf, open(os.path.join(RES, "calibration_bins.json"), "w"), indent=1)
fig.tight_layout(); save(fig, os.path.join(FIG, "S2_Fig"))

# ---- Fig 3: confusion matrices summed over the three repeats (row-normalised colour, counts printed) ----
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3))
for ax, m in zip(axes, MODELS):
    C = np.array(summ["models"][m]["confusion_all_repeats"]); R = C / C.sum(1, keepdims=True)
    ax.imshow(np.sqrt(R), cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    for i in range(K):
        for j in range(K):
            if C[i, j]:
                ax.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=5.3, color="white" if R[i, j] > 0.5 else INK)
    ax.set_xticks(range(K)); ax.set_yticks(range(K))
    ax.set_xticklabels(CLASSES, fontsize=5.5, rotation=90); ax.set_yticklabels(CLASSES, fontsize=5.5)
    ax.set_title(MODEL_LABEL[m], loc="left", fontsize=8); ax.set_xlabel("Predicted", fontsize=6.5)
axes[0].set_ylabel("True", fontsize=6.5)
fig.tight_layout(); save(fig, os.path.join(FIG, "Fig2"))

# ---- Fig 4: ablations ----
ABL = [("main", "Reference: log2 TPM, top-5,000 genes, scaled"), ("no_sexgenes", "chrY genes and XIST removed"),
       ("no_scaling", "No standardisation"), ("raw_tpm", "Untransformed TPM"),
       ("raw_noscale", "Untransformed TPM, no standardisation"),
       ("k100", "Top-100 genes"), ("k20", "Top-20 genes")]
abl = {}
for cfg, _ in ABL:
    files = glob.glob(os.path.join(RES, f"cv_{cfg}_*.json"))
    files = [f for f in files if not (cfg == "main" and "lr-svm-xgb-mlp" not in f)]
    for f in files:
        for r in json.load(open(f))["results"]:
            if r["rep"] != 0:
                continue
            abl.setdefault((cfg, r["model"]), np.full((n, K), np.nan))[r["test_idx"]] = np.array(r["proba"])
rows = []
for cfg, lab in ABL:
    for m in MODELS:
        P = abl.get((cfg, m))
        if P is None or np.isnan(P).any():
            continue
        Pc = np.clip(P, 1e-15, 1); Pc /= Pc.sum(1, keepdims=True)
        rows.append(dict(config=cfg, label=lab, model=m, errors=int((P.argmax(1) != y).sum()),
                         balanced_accuracy=balanced_accuracy_score(y, P.argmax(1)),
                         log_loss=log_loss(y, Pc, labels=range(K))))
json.dump(rows, open(os.path.join(RES, "ablations.json"), "w"), indent=1)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, metric, lab in [(axes[0], "errors", f"A  Errors among {n:,} participants"), (axes[1], "log_loss", "B  Log loss")]:
    for i, m in enumerate(MODELS):
        for j, (cfg, _) in enumerate(ABL):
            r = [x for x in rows if x["config"] == cfg and x["model"] == m]
            if r:
                ax.scatter(r[0][metric], j + (i - 1.5) * 0.17, s=16, c=MODEL_COLOR[m], edgecolors="white",
                           linewidths=0.4, zorder=3, label=MODEL_LABEL[m] if j == 0 else None)
    ax.set_yticks(range(len(ABL))); ax.set_yticklabels([l for _, l in ABL], fontsize=6.8); ax.invert_yaxis()
    ax.set_title(lab, loc="left"); ax.grid(axis="y", visible=False)
    if metric == "log_loss":
        ax.set_xlim(0, None); ax.xaxis.set_major_locator(plt.MaxNLocator(5))
axes[0].legend(loc="lower right", fontsize=6.5)
fig.tight_layout(); save(fig, os.path.join(FIG, "Fig5"))

# ---- Fig 5: SHAP stability ----
sh = {c: json.load(open(os.path.join(RES, f"shap_{c}.json"))) for c in ("main", "no_sexgenes")
      if os.path.exists(os.path.join(RES, f"shap_{c}.json"))}
if sh:
    fig, axes = plt.subplots(1, len(sh), figsize=(7.2, 3.9))
    axes = np.atleast_1d(axes)
    for ax, (c, d) in zip(axes, sh.items()):
        top = d["top_genes"][:20][::-1]
        v = [t["mean_abs_shap"] for t in top]; sd = [t["sd_abs_shap"] for t in top]
        cols = [CLASS_COLOR[t["dominant_class"]] for t in top]
        ax.barh(range(20), v, xerr=sd, color=cols, height=0.7, error_kw=dict(ecolor=INK2, lw=0.6, capsize=0))
        ax.set_yticks(range(20))
        ax.set_yticklabels([f"{t['gene_name']} ({t['chrom'].replace('chr', '')})  {t['topk_frequency']}/{d['n_folds']}" for t in top], fontsize=6.3)
        ax.set_xlabel("Mean |SHAP| (log-odds), mean ± SD over outer folds")
        ax.set_title(("A  All genes eligible" if c == "main" else "B  chrY genes and XIST excluded")
                     + (f"\nshare of |SHAP| on chrY genes: {100 * d['share_chrY_mean']:.1f}%, XIST: {100 * d['share_xist_mean']:.1f}%" if c == "main" else f"\n{d['n_folds']} outer folds (repeat 1)"),
                     loc="left", fontsize=7.5)
        ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLOR[c]) for c in CLASSES]
    fig.legend(handles, [f"largest contribution: {c}" for c in CLASSES], loc="lower center", ncol=6, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, os.path.join(FIG, "Fig6"))
# ---- Fig 4: external CPTAC evaluation ----
EX = os.path.join(RES, "external_summary.json")
if os.path.exists(EX):
    ex = json.load(open(EX)); E = json.load(open(os.path.join(RES, "external_main.json")))
    from common import load as _load
    Xe, ye, _, se, _ = _load("cptac"); ins = ye >= 0; oos = (se.label == "out_of_scope").values
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1.1]))
    ax = axes[0]; pres = ex["present_classes"]
    for i, m in enumerate(MODELS):
        rr = ex["models"][m]["recall"]
        ax.scatter([rr[c] for c in pres], np.arange(len(pres)) + (i - 1.5) * 0.15, s=16, c=MODEL_COLOR[m],
                   edgecolors="white", linewidths=0.4, zorder=3, label=MODEL_LABEL[m])
    ax.set_yticks(range(len(pres))); ax.set_yticklabels([f"{c} (n={int((ye == CLASSES.index(c)).sum())})" for c in pres], fontsize=6.5)
    ax.invert_yaxis(); ax.set_xlabel("Recall in CPTAC"); ax.set_title("A  External recall by class", loc="left")
    ax.legend(fontsize=5.8, loc="lower left"); ax.grid(axis="y", visible=False)
    ax = axes[1]; m = "lr"; C = np.array(ex["models"][m]["confusion"]); rows = [CLASSES.index(c) for c in pres]
    C = C[rows]; R = C / C.sum(1, keepdims=True)
    ax.imshow(np.sqrt(R), cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
    for i in range(C.shape[0]):
        for j in range(K):
            if C[i, j]:
                ax.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=5.5, color="white" if R[i, j] > 0.5 else INK)
    ax.set_xticks(range(K)); ax.set_xticklabels(CLASSES, fontsize=5.5, rotation=90); ax.set_yticks(range(len(pres))); ax.set_yticklabels(pres, fontsize=6)
    ax.set_title("B  Logistic regression, CPTAC", loc="left"); ax.set_xlabel("Predicted", fontsize=6.5)
    ax = axes[2]; bins = np.linspace(1 / K, 1, 21)
    for m in ["lr"]:
        P = np.array(E["models"][m]["proba"])
        ax.hist(P[ins].max(1), bins=bins, color=CLASS_COLOR["BRCA"], alpha=0.85, label=f"in-scope tumours (n={ins.sum()})", density=True)
        ax.hist(P[oos].max(1), bins=bins, color=CLASS_COLOR["GBM"], alpha=0.6, label=f"out-of-scope tumours (n={oos.sum()})", density=True)
    ax.set_xlabel("Highest predicted probability"); ax.set_ylabel("Density"); ax.set_title("C  Confidence, logistic regression", loc="left")
    ax.legend(fontsize=5.8, loc="upper left")
    fig.tight_layout(); save(fig, os.path.join(FIG, "Fig4"))
print("figures written")
