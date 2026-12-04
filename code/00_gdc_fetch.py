"""Download the full cohort from the GDC and export compact chunks for the re-analysis.

Run on a computer with internet access, from the gdc-client_2.3_Windows_x64 folder:
    python gdc_fetch.py

What it does
1. Queries the GDC API for open-access STAR-Counts files of
   TCGA-BRCA, TCGA-GBM, TCGA-LUAD, TCGA-PRAD, TCGA-LUSC, TCGA-LGG (development cohort)
   and all CPTAC projects (candidate external cohort).
2. Keeps primary-tumour samples only and one file per participant (first sample/file ID in sorted order).
3. Downloads each selected file to DATA_full/<file_id>/ (files already present in DATA/ are reused;
   interrupted runs resume where they stopped).
4. Writes export_full/: expr_XX.npz chunks (log2(TPM+1), float16, 300 samples each),
   genes.csv, samples.csv, and query_all_files.csv (every file returned, before selection).
Needs: python with requests, pandas, numpy (all in Anaconda).
"""
import os, glob, json, time, shutil, sys
import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
API = "https://api.gdc.cancer.gov"
DL = os.path.join(ROOT, "DATA_full"); OUT = os.path.join(ROOT, "export_full")
os.makedirs(DL, exist_ok=True); os.makedirs(OUT, exist_ok=True)
TCGA = ["TCGA-BRCA", "TCGA-GBM", "TCGA-LUAD", "TCGA-PRAD", "TCGA-LUSC", "TCGA-LGG"]
FIELDS = ",".join([
    "file_id", "file_name", "file_size", "cases.submitter_id", "cases.case_id",
    "cases.project.project_id", "cases.project.program.name", "cases.primary_site", "cases.disease_type",
    "cases.demographic.gender", "cases.diagnoses.primary_diagnosis", "cases.diagnoses.tissue_or_organ_of_origin",
    "cases.samples.sample_type", "cases.samples.submitter_id", "cases.samples.tissue_type"])


def query(project_filter):
    filt = {"op": "and", "content": [
        project_filter,
        {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
        {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}},
        {"op": "=", "content": {"field": "access", "value": "open"}}]}
    rows, start = [], 0
    while True:
        r = requests.post(f"{API}/files", json=dict(filters=filt, fields=FIELDS, format="JSON", size=1000, **{"from": start}), timeout=120)
        r.raise_for_status(); j = r.json()["data"]
        for h in j["hits"]:
            c = h["cases"][0]; s = c.get("samples", [{}])[0]; dx = (c.get("diagnoses") or [{}])[0]
            rows.append(dict(file_id=h["file_id"], file_name=h["file_name"], file_size=h.get("file_size"),
                             participant=c.get("submitter_id"), case_id=c.get("case_id"),
                             project=c["project"]["project_id"], program=c["project"]["program"]["name"],
                             primary_site=c.get("primary_site"), disease_type=c.get("disease_type"),
                             gender=(c.get("demographic") or {}).get("gender"),
                             primary_diagnosis=dx.get("primary_diagnosis"), tissue_or_organ=dx.get("tissue_or_organ_of_origin"),
                             sample_type=s.get("sample_type"), sample_id=s.get("submitter_id"), tissue_type=s.get("tissue_type")))
        start += len(j["hits"])
        if start >= j["pagination"]["total"] or not j["hits"]:
            return rows


print("querying GDC ...")
rows = query({"op": "in", "content": {"field": "cases.project.project_id", "value": TCGA}})
rows += query({"op": "=", "content": {"field": "cases.project.program.name", "value": "CPTAC"}})
q = pd.DataFrame(rows).drop_duplicates("file_id")
q.to_csv(os.path.join(OUT, "query_all_files.csv"), index=False)
print(q.groupby(["project", "sample_type"]).size().to_string())

sel = (q[q.sample_type == "Primary Tumor"].sort_values(["participant", "sample_id", "file_id"])
       .drop_duplicates(["project", "participant"]).reset_index(drop=True))
print("\nselected primary tumours per project:\n" + sel.project.value_counts().to_string())

# reuse files already downloaded by gdc-client
local = {os.path.basename(p): p for p in glob.glob(os.path.join(ROOT, "DATA", "**", "*.tsv"), recursive=True)}
def fetch(file_id, dst):
    for attempt in range(4):
        try:
            with requests.get(f"{API}/data/{file_id}", timeout=(30, 120), stream=True) as resp:
                resp.raise_for_status()
                with open(dst + ".part", "wb") as f:
                    for chunk in resp.iter_content(1 << 16):
                        f.write(chunk)
            os.replace(dst + ".part", dst)
            return True
        except Exception as e:
            print("  retry", file_id, type(e).__name__); time.sleep(10 * (attempt + 1))
    return False


paths, failed = [], []
for i, r in sel.iterrows():
    dst = os.path.join(DL, r.file_id, r.file_name)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if r.file_name in local:
            shutil.copy(local[r.file_name], dst)
        elif not fetch(r.file_id, dst):
            failed.append(r.file_id)          # skip for now, try again at the end
    paths.append(dst)
    if i % 100 == 0:
        print(f"  {i + 1}/{len(sel)} files ready, {len(failed)} postponed"); sys.stdout.flush()

for rnd in range(3):                          # second chances for postponed files
    if not failed:
        break
    print(f"retrying {len(failed)} postponed files (round {rnd + 1}) ..."); time.sleep(60)
    left = []
    for fid in failed:
        r = sel[sel.file_id == fid].iloc[0]
        if not fetch(fid, os.path.join(DL, fid, r.file_name)):
            left.append(fid)
    failed = left
if failed:
    pd.Series(failed, name="file_id").to_csv(os.path.join(OUT, "still_missing.csv"), index=False)
    sys.exit(f"{len(failed)} files could not be downloaded (listed in export_full/still_missing.csv). "
             "Run the script again later; everything already downloaded is kept.")

genes = None
for k in range(0, len(sel), 300):
    mats = []
    for p in paths[k:k + 300]:
        df = pd.read_csv(p, sep="\t", comment="#")
        df = df[df.gene_id.str.startswith("ENSG") & df.gene_type.isin(["protein_coding", "lncRNA"])]
        if genes is None:
            genes = df[["gene_id", "gene_name", "gene_type"]].reset_index(drop=True)
            genes.to_csv(os.path.join(OUT, "genes.csv"), index=False)
        assert (df.gene_id.values == genes.gene_id.values).all(), p
        mats.append(np.log2(df.tpm_unstranded.values.astype(np.float64) + 1).astype(np.float16))
    np.savez_compressed(os.path.join(OUT, f"expr_{k // 300:02d}.npz"), X=np.vstack(mats), file_id=sel.file_id.values[k:k + 300])
    print(f"  wrote chunk {k // 300:02d}")
sel.to_csv(os.path.join(OUT, "samples.csv"), index=False)
print("done ->", OUT)
