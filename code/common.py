"""Shared data loading and preprocessing for the TCGA six-project analysis."""
import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
# six TCGA projects; class names are the TCGA project codes
CLASSES = ["BRCA", "GBM", "LGG", "LUAD", "LUSC", "PRAD"]
ORGAN = {"BRCA": "Breast", "GBM": "Brain", "LGG": "Brain", "LUAD": "Lung", "LUSC": "Lung", "PRAD": "Prostate"}


def load(cohort="tcga"):
    """Return X (log2(TPM+1), float32), y (int; -1 if out of scope), groups (participant), samples, genes."""
    X = np.load(os.path.join(DATA, f"X_{cohort}.npy")).astype(np.float32)
    s = pd.read_csv(os.path.join(DATA, f"samples_{cohort}.csv"))
    g = pd.read_csv(os.path.join(DATA, "genes_annotated.csv"))
    lab = s["label"] if "label" in s else s["project"].str.replace("TCGA-", "")
    y = lab.map(lambda v: CLASSES.index(v) if v in CLASSES else -1).values
    return X, y, s["participant"].values, s, g


class TopVariance(BaseEstimator, TransformerMixin):
    """Unsupervised filter fitted on the training fold only: keep the k most variable genes.

    `exclude` is a boolean mask of genes that are never eligible (used for the chrY/XIST ablation).
    """

    def __init__(self, k=5000, exclude=None):
        self.k = k
        self.exclude = exclude

    def fit(self, X, y=None):
        v = X.var(axis=0).astype(np.float64)
        if self.exclude is not None:
            v[self.exclude] = -np.inf
        k = min(self.k, X.shape[1])
        self.idx_ = np.sort(np.argsort(-v, kind="stable")[:k])
        return self

    def transform(self, X):
        return X[:, self.idx_]
