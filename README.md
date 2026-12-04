# Tumour-type classification from RNA-seq: leakage-controlled evaluation in TCGA and external validation in CPTAC

This repository holds the code that rebuilds both cohorts from Genomic Data Commons (GDC) files and reproduces every number, table and figure in the manuscript.

## Requirements

- Python 3.13, with the packages pinned in `environment.yml`:
  ```
  conda env create -f environment.yml
  ```
- Internet access to `api.gdc.cancer.gov`. All data are open-access. The download is about 22 GB.
- About 6–8 hours of computing time on a 2-core machine.

## Steps

1. **Download the data.** Run `python code/00_gdc_fetch.py`.
   - It queries the GDC for STAR-Counts files of six TCGA projects (BRCA, GBM, LGG, LUAD, LUSC, PRAD) and of all CPTAC projects.
   - It keeps one primary tumour per participant and downloads the files. An interrupted run resumes where it stopped.
   - It writes log2(TPM+1) chunks to `export_full/`.

2. **Assemble the inputs.** Stack the chunks into `data/X_tcga.npy` and `data/X_cptac.npy`, with matching `samples_tcga.csv` and `samples_cptac.csv` (split on the `program` column). Then run:
   ```
   python code/prepare_v2.py
   ```
   It adds the CPTAC class labels and the sex inferred from expression. `data/genes_annotated.csv` gives GENCODE v36 chromosome assignments; these come from `annot/gencode_v36_genes.csv.gz`.

3. **Run the analysis.**
   ```
   cd code
   python nested_cv.py --config main --repeats 3 --models lr,svm,xgb,mlp
   python external.py
   python nested_cv.py --config no_sexgenes --repeats 1 --models lr,svm,xgb,mlp
   python nested_cv.py --config raw_noscale --repeats 1 --models lr,svm,mlp
   python nested_cv.py --config raw_tpm --repeats 1 --models lr,mlp
   python nested_cv.py --config no_scaling --repeats 1 --models lr,mlp
   python nested_cv.py --config k100 --repeats 1 --models lr,svm,xgb,mlp
   python nested_cv.py --config k20 --repeats 1 --models lr,svm,xgb,mlp
   python evaluate.py ../results/cv_main_lr-svm-xgb-mlp.json
   python external_eval.py
   python shap_stability.py ../results/cv_main_lr-svm-xgb-mlp.json main
   python shap_stability.py ../results/cv_no_sexgenes_lr-svm-xgb-mlp.json no_sexgenes
   python error_cases.py
   python fig_cohort_pca.py
   python fig_results.py
   python make_tables.py
   python make_supplement.py
   ```

   `make_tables.py` writes `paper/generated/numbers.tex`. Every number in the manuscripts is a macro defined there, so no value is typed by hand.

   `results/thesis_matrix.json` describes the sample composition of the expression matrix used in the authors' earlier Master's-thesis analysis. It was derived from the earlier download's GDC metadata.

## Design guarantees in the code

- **Grouped splits.** Outer and inner splits are participant-grouped (`StratifiedGroupKFold`). Participant disjointness is asserted for every fold.
- **Preprocessing inside the pipeline.** Gene filtering, transformation and standardisation are pipeline steps, refitted inside each training fold.
- **Identical tuning.** All models are tuned with the same inner splits and criterion (log loss).
- **External evaluation.** Models are tuned and fitted on TCGA only and applied unchanged to CPTAC.

## Licence

The code is released under the MIT licence (`LICENSE`). TCGA and CPTAC data are subject to the GDC data use policies.
