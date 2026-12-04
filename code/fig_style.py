import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# validated categorical palette (fixed order, never cycled)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"; INK2 = "#666666"; GRID = "#e6e6e6"
MODEL_LABEL = {"lr": "Logistic regression", "svm": "SVM", "xgb": "XGBoost", "mlp": "MLP"}
MODEL_COLOR = {"lr": CAT[0], "svm": CAT[1], "xgb": CAT[2], "mlp": CAT[3]}
CLASS_COLOR = {"BRCA": CAT[0], "GBM": CAT[1], "LGG": CAT[2], "LUAD": CAT[3], "LUSC": CAT[4], "PRAD": CAT[5]}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 600, "figure.dpi": 150, "lines.linewidth": 2,
})


def save(fig, path):
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".tif", bbox_inches="tight", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(path + ".png", bbox_inches="tight", dpi=300)
    plt.close(fig)
