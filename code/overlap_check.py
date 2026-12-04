"""Check that no CPTAC tumour is a re-sequenced TCGA specimen.

1. Identifier check: no CPTAC participant or sample identifier has the TCGA barcode form.
2. Expression check: for every CPTAC tumour, the highest Pearson correlation (log2 TPM+1, 5,000 most
   variable TCGA genes) with any TCGA tumour, compared with the highest correlation between two
   different TCGA participants of the same project. A re-sequenced specimen would sit far above
   the TCGA nearest-neighbour distribution.
"""
import json, os
import numpy as np
import pandas as pd
from common import load, CLASSES, TopVariance

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
X, y, _, s, g = load("tcga"); Xe, ye, _, se, _ = load("cptac")
idcols = ["participant", "sample_id", "case_id"]
tcga_like = se[idcols].astype(str).apply(lambda c: c.str.contains(r"TCGA-", regex=True)).any(axis=1)

f = TopVariance(5000).fit(X); A = f.transform(X).astype(np.float64); B = f.transform(Xe).astype(np.float64)
z = lambda M: (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
A, B = z(A), z(B); k = A.shape[1]
C_ext = B @ A.T / k                                   # CPTAC x TCGA correlations
C_int = A @ A.T / k; np.fill_diagonal(C_int, -1)      # TCGA x TCGA, self excluded
nn_ext = C_ext.max(1); nn_int = np.array([C_int[i, y == y[i]].max() for i in range(len(y))])
thr = float(np.max(nn_int))
out = dict(n_cptac=int(len(se)), cptac_ids_with_tcga_form=int(tcga_like.sum()),
           tcga_nn_corr_median=float(np.median(nn_int)), tcga_nn_corr_max=thr,
           tcga_nn_corr_p999=float(np.quantile(nn_int, 0.999)),
           cptac_nn_corr_median=float(np.median(nn_ext)), cptac_nn_corr_max=float(nn_ext.max()),
           cptac_above_tcga_max=int((nn_ext > thr).sum()),
           by_label={lab: dict(n=int((se.label == lab).sum()), median=float(np.median(nn_ext[se.label == lab])),
                               max=float(nn_ext[se.label == lab].max()))
                     for lab in ["BRCA", "GBM", "LUAD", "LUSC"]})
json.dump(out, open(os.path.join(RES, "overlap_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
