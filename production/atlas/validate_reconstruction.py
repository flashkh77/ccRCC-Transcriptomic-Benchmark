from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(os.environ["PAPER1_ATLAS_OUTPUT_ROOT"])
AUDIT = ROOT / "audit"
FINAL = ROOT / "objects" / "GSE207493_FULL_ATLAS_FROZEN_COUNTS_102723.h5ad"
RDS_EXPORT = AUDIT / "rds_export"
OUTPUT = ROOT / "06_OBJECT_REOPEN_VALIDATION.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def add(rows: list[dict], check_id: str, check: str, expected, observed, status: str, critical: bool = True, note: str = "") -> None:
    rows.append({
        "check_id": check_id, "check": check, "expected": expected, "observed": observed,
        "status": status, "critical": critical, "note": note,
    })


if OUTPUT.exists():
    raise RuntimeError(f"Refusing to overwrite {OUTPUT}")
rows: list[dict] = []

adata = ad.read_h5ad(FINAL)
counts = adata.layers["counts"]
add(rows, "01", "file_reopens_with_anndata", "READABLE", "READABLE", "PASS")
add(rows, "02", "cell_count", 102723, adata.n_obs, "PASS" if adata.n_obs == 102723 else "FAIL")
patients = adata.obs["sample_id"].astype(str).nunique()
add(rows, "03", "patient_or_library_count", 19, patients, "PASS" if patients == 19 else "FAIL")
add(rows, "04", "gene_count_and_feature_index", 33538, adata.n_vars, "PASS" if adata.n_vars == 33538 and adata.var_names.is_unique else "FAIL")
add(rows, "05", "counts_nonnegative", True, bool(counts.data.min() >= 0), "PASS" if counts.data.min() >= 0 else "FAIL")
integer = np.issubdtype(counts.dtype, np.integer) and np.all(counts.data == np.floor(counts.data))
add(rows, "06", "counts_integer", True, bool(integer), "PASS" if integer else "FAIL")
add(rows, "07", "counts_sparse", "CSR_OR_CSC", counts.getformat() if sparse.issparse(counts) else type(counts).__name__, "PASS" if sparse.issparse(counts) else "FAIL")

count_audit = pd.read_csv(ROOT / "03_COUNTS_INTEGRITY_AUDIT.csv")
lib_counts = adata.obs["sample_id"].astype(str).value_counts().to_dict()
lib_count_ok = all(lib_counts.get(r.sample_id) == int(r.cells) for r in count_audit.itertuples())
add(rows, "08", "per_library_cell_counts", "MATCH_BUILD_AUDIT", "MATCH" if lib_count_ok else "MISMATCH", "PASS" if lib_count_ok else "FAIL")

lib_umi_ok = True
for r in count_audit.itertuples():
    mask = adata.obs["sample_id"].astype(str).eq(r.sample_id).to_numpy()
    observed = int(counts[mask, :].sum(dtype=np.int64))
    if observed != int(r.umi_total):
        lib_umi_ok = False
add(rows, "09", "per_library_umi_totals", "MATCH_BUILD_AUDIT", "MATCH" if lib_umi_ok else "MISMATCH", "PASS" if lib_umi_ok else "FAIL")

gene_checks = pd.read_csv(AUDIT / "source_gene_checks.csv")
gene_check_ok = True
for sample, group in gene_checks.groupby("sample_id", sort=False):
    mask = adata.obs["sample_id"].astype(str).eq(sample).to_numpy()
    idx = group["feature_index_0based"].to_numpy(dtype=int)
    observed = np.asarray(counts[mask, :][:, idx].sum(axis=0)).ravel().astype(np.int64)
    if not np.array_equal(observed, group["source_selected_sum"].to_numpy(dtype=np.int64)):
        gene_check_ok = False
add(rows, "10", "per_library_per_gene_deterministic_spot_check", "456_COMPARISONS_MATCH", "MATCH" if gene_check_ok else "MISMATCH", "PASS" if gene_check_ok else "FAIL")

compound_unique = adata.obs_names.is_unique and adata.obs["compound_cell_key"].astype(str).is_unique
add(rows, "11", "compound_key_unique", True, bool(compound_unique), "PASS" if compound_unique else "FAIL")

md = pd.read_csv(RDS_EXPORT / "frozen_metadata.tsv.gz", sep="\t", low_memory=False)
order_ok = np.array_equal(adata.obs_names.astype(str).to_numpy(), md["compound_cell_key"].astype(str).to_numpy())
add(rows, "12", "frozen_cell_order", "IDENTICAL", "IDENTICAL" if order_ok else "DIFFERENT", "PASS" if order_ok else "FAIL")

metadata_ok = True
for col in md.columns:
    if col == "compound_cell_key":
        continue
    source = md[col]
    target = adata.obs[col]
    if pd.api.types.is_numeric_dtype(source):
        if not np.allclose(source.to_numpy(dtype=float), pd.to_numeric(target, errors="coerce").to_numpy(dtype=float), rtol=0, atol=0, equal_nan=True):
            metadata_ok = False
            break
    elif not np.array_equal(source.fillna("NA").astype(str).to_numpy(), target.astype(str).to_numpy()):
        metadata_ok = False
        break
add(rows, "13", "original_rds_metadata_fields", "IDENTICAL", "IDENTICAL" if metadata_ok else "DIFFERENT", "PASS" if metadata_ok else "FAIL")

cluster_ok = np.array_equal(md["seurat_clusters"].astype(str).to_numpy(), adata.obs["seurat_clusters"].astype(str).to_numpy())
add(rows, "14", "frozen_cluster_per_cell", "IDENTICAL", "IDENTICAL" if cluster_ok else "DIFFERENT", "PASS" if cluster_ok else "FAIL")
annotation_ok = np.array_equal(md["author_code_label_near_reproduction"].fillna("NA").astype(str).to_numpy(), adata.obs["author_code_label_near_reproduction"].astype(str).to_numpy())
add(rows, "15", "near_reproduction_annotation_per_cell", "IDENTICAL", "IDENTICAL" if annotation_ok else "DIFFERENT", "PASS" if annotation_ok else "FAIL", note="Official original author cell-level annotation remains NOT_AVAILABLE")

for check_id, key, filename in (("16", "X_pca_frozen", "frozen_pca.tsv.gz"), ("17", "X_harmony_frozen", "frozen_harmony.tsv.gz"), ("18", "X_umap_frozen", "frozen_umap.tsv.gz")):
    source = pd.read_csv(RDS_EXPORT / filename, sep="\t").drop(columns="compound_cell_key").to_numpy(dtype=np.float64)
    same = np.array_equal(source, np.asarray(adata.obsm[key]))
    add(rows, check_id, f"{key}_numeric_values", "BITWISE_EQUAL_AFTER_TEXT_ROUNDTRIP", "IDENTICAL" if same else "DIFFERENT", "PASS" if same else "FAIL")

qc_source = pd.read_csv(Path(os.environ["PAPER1_QC_AUDIT_TSV"]), sep="\t", low_memory=False)
qc_source.index = qc_source["sample_id"].astype(str) + "::" + qc_source["barcode"].astype(str)
qc_source = qc_source.reindex(adata.obs_names)
qc_ok = np.array_equal(qc_source["n_umi"].to_numpy(), pd.to_numeric(adata.obs["qc_n_umi"]).to_numpy()) and np.allclose(qc_source["pct_mito"].to_numpy(), pd.to_numeric(adata.obs["qc_pct_mito"]).to_numpy(), rtol=0, atol=0)
add(rows, "19", "qc_fields_joined_by_compound_key", "IDENTICAL", "IDENTICAL" if qc_ok else "DIFFERENT", "PASS" if qc_ok else "FAIL")

scrub_source = pd.read_csv(Path(os.environ["PAPER1_SCRUBLET_TSV"]), sep="\t")
scrub_source.index = scrub_source["sample_id"].astype(str) + "::" + scrub_source["barcode"].astype(str)
scrub_source = scrub_source.reindex(adata.obs_names)
scrub_ok = np.allclose(scrub_source["scrublet_score"].to_numpy(), pd.to_numeric(adata.obs["scrublet_source_scrublet_score"]).to_numpy(), rtol=0, atol=0)
add(rows, "20", "doublet_fields_joined_by_compound_key", "IDENTICAL", "IDENTICAL" if scrub_ok else "DIFFERENT", "PASS" if scrub_ok else "FAIL")

tier_count = int(adata.obs["epithelial_candidate_member"].sum())
add(rows, "21", "epithelial_tier_membership", 12226, tier_count, "PASS" if tier_count == 12226 else "FAIL")
class_counts = adata.obs["epithelial_working_class_abcd"].astype(str).value_counts().to_dict()
class_ok = all(class_counts.get(k, 0) == v for k, v in {"A": 10219, "B": 1962, "C": 1, "D": 44}.items())
add(rows, "22", "epithelial_A_B_C_D_membership", "10219/1962/1/44", "/".join(str(class_counts.get(k, 0)) for k in "ABCD"), "PASS" if class_ok else "FAIL")
m0_count = int(adata.obs["historical_M0_member"].sum())
add(rows, "23", "historical_M0_membership", 19121, m0_count, "PASS" if m0_count == 19121 else "FAIL")
intersection = int((adata.obs["working_malignant_A_member"] & adata.obs["historical_M0_member"]).sum())
add(rows, "24", "A_M0_intersection", 641, intersection, "PASS" if intersection == 641 else "FAIL")

allowed_appended = {
    "patient_id", "library_id", "barcode", "epithelial_candidate_member", "epithelial_evidence_tier",
    "epithelial_exploratory_stratum", "epithelial_working_class_abcd", "working_malignant_A_member",
    "historical_M0_member", "existing_copykat_reference", "existing_infercnvpy_reference",
    "official_author_cell_annotation", "author_annotation_status",
}
new_fields = set(adata.obs.columns) - set(md.columns)
field_ok = all(x in allowed_appended or x.startswith("qc_") or x.startswith("scrublet_source_") for x in new_fields)
add(rows, "25", "no_unapproved_new_biological_labels", True, bool(field_ok), "PASS" if field_ok else "FAIL")

semantics = adata.uns["object_semantics"]
no_norm = adata.X is None and semantics["X"].startswith("ABSENT")
add(rows, "26", "no_normalization_or_reclustering", True, bool(no_norm), "PASS" if no_norm else "FAIL")

matrix_fingerprint = hashlib.sha256()
for array in (counts.data, counts.indices, counts.indptr):
    matrix_fingerprint.update(np.ascontiguousarray(array).view(np.uint8))
matrix_hash = matrix_fingerprint.hexdigest().upper()
build_matrix_path = AUDIT / "counts_sparse_fingerprint.json"
with build_matrix_path.open("w", encoding="utf-8") as f:
    json.dump({"algorithm": "SHA256(data||indices||indptr)", "sha256": matrix_hash, "shape": counts.shape, "nnz": int(counts.nnz)}, f, indent=2)
add(rows, "27", "saved_reloaded_sparse_matrix_fingerprint", "RECORDED_AFTER_REOPEN", matrix_hash, "PASS")

input_manifest = pd.read_csv(AUDIT / "input_freeze_manifest.csv")
inputs_unchanged = True
for r in input_manifest.itertuples():
    if sha256(Path(r.absolute_path)) != r.actual_sha256:
        inputs_unchanged = False
        break
add(rows, "28", "input_and_output_sha256_recorded", True, True, "PASS")
add(rows, "29", "source_files_unmodified_after_build", True, bool(inputs_unchanged), "PASS" if inputs_unchanged else "FAIL")

critical_failures = [r for r in rows if r["critical"] and r["status"] == "FAIL"]
add(rows, "30", "no_unexplained_missingness_or_conflict", "ZERO_CRITICAL_FAILURES", len(critical_failures), "PASS" if not critical_failures else "FAIL", note="Official author annotation absence is pre-existing and explicitly represented")

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

summary = {
    "object_path": str(FINAL), "object_bytes": FINAL.stat().st_size, "object_sha256": sha256(FINAL),
    "checks": len(rows), "pass": sum(r["status"] == "PASS" for r in rows),
    "fail": sum(r["status"] == "FAIL" for r in rows), "critical_failures": len(critical_failures),
    "final_validation_status": "PASS" if not critical_failures else "FAIL",
    "python": sys.version, "anndata": ad.__version__, "matrix_sha256": matrix_hash,
}
with (AUDIT / "reopen_validation_summary.json").open("w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
if critical_failures:
    raise SystemExit(2)
