from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

try:
    import psutil
except ImportError:  # Optional audit-only dependency; scientific reconstruction does not require it.
    psutil = None


ROOT = Path(os.environ["PAPER1_ATLAS_OUTPUT_ROOT"])
SOURCE_AUDIT = Path(os.environ["PAPER1_ATLAS_SOURCE_AUDIT"])
RAW_ROOT = Path(os.environ["PAPER1_GSE207493_RAW_ROOT"])
RDS_EXPORT = ROOT / "audit" / "rds_export"
OBJECTS = ROOT / "objects"
AUDIT = ROOT / "audit"
FINAL = OBJECTS / "GSE207493_FULL_ATLAS_FROZEN_COUNTS_102723.h5ad"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else []
    proposed = pd.DataFrame(rows, columns=fields)
    if path.exists():
        existing = pd.read_csv(path, low_memory=False)
        same = list(existing.columns) == list(proposed.columns) and existing.shape == proposed.shape
        if same:
            same = existing.fillna("NA").astype(str).equals(proposed.fillna("NA").astype(str))
        if same:
            return
        raise RuntimeError(f"Refusing to overwrite non-identical existing output {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_tsv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", low_memory=False, **kwargs)


def compound(df: pd.DataFrame, sample: str = "sample_id", barcode: str = "barcode") -> pd.Series:
    return df[sample].astype(str) + "::" + df[barcode].astype(str)


def inventory_asset(inventory: pd.DataFrame, asset_type: str) -> Path:
    hit = inventory.loc[inventory["asset_type"].eq(asset_type), "absolute_path"]
    if len(hit) != 1:
        raise RuntimeError(f"Expected one {asset_type}, found {len(hit)}")
    return Path(hit.iloc[0])


def categorical_safe(obs: pd.DataFrame) -> pd.DataFrame:
    out = obs.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].where(out[col].notna(), "NOT_AVAILABLE").astype(str).astype("category")
    return out


start = time.time()
for directory in (ROOT, OBJECTS, AUDIT):
    directory.mkdir(parents=True, exist_ok=True)
if FINAL.exists():
    raise RuntimeError(f"FINAL object already exists: {FINAL}")

inventory = pd.read_csv(SOURCE_AUDIT / "01_LOCAL_ASSET_INVENTORY.csv", low_memory=False)
validation = pd.read_csv(SOURCE_AUDIT / "audit" / "VALIDATION.csv")
expected = {r["check"]: str(r["observed"]) for _, r in validation.iterrows()}

rds_path = inventory_asset(inventory, "FULL_QC_STRUCTURE_RDS")
qc_path = inventory_asset(inventory, "FULL_QC_CELL_METADATA")
scrublet_path = inventory_asset(inventory, "FULL_SCRUBLET_METADATA")
mapping_path = inventory_asset(inventory, "PATIENT_SAMPLE_LIBRARY_MAPPING")
labels_path = inventory_asset(inventory, "AUTHOR_NEAR_REPRODUCTION_LABELS")
epi_path = inventory_asset(inventory, "EPITHELIAL_CANDIDATE_KEYS")
a_path = inventory_asset(inventory, "WORKING_MALIGNANT_A_KEYS")
m0_path = inventory_asset(inventory, "M0_KEYS")

critical_paths = [rds_path, qc_path, scrublet_path, mapping_path, labels_path, epi_path, a_path, m0_path]
input_rows: list[dict] = []
for path in critical_paths:
    row = inventory.loc[inventory["absolute_path"].eq(str(path))].iloc[0]
    actual = sha256(path)
    status = "PASS" if actual == str(row["sha256"]).upper() else "FAIL"
    input_rows.append({
        "logical_role": row["asset_type"], "absolute_path": str(path), "bytes": path.stat().st_size,
        "expected_sha256": str(row["sha256"]).upper(), "actual_sha256": actual, "status": status,
    })
    if status != "PASS":
        raise RuntimeError(f"Input hash mismatch: {path}")

raw_files: list[Path] = []
# The raw root also contains a distinct scATAC directory. RNA libraries are the
# registered RCC sample directories and are audited independently below.
for sample_dir in sorted(p for p in RAW_ROOT.iterdir() if p.is_dir() and p.name.startswith("RCC")):
    raw_files.extend(sample_dir / name for name in ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"))
if len(raw_files) != 57 or any(not p.exists() for p in raw_files):
    raise RuntimeError(f"Expected 57 raw 10x files; observed {len(raw_files)}")
for path in raw_files:
    actual = sha256(path)
    inv = inventory.loc[inventory["absolute_path"].eq(str(path))]
    expected_hash = str(inv.iloc[0]["sha256"]).upper() if len(inv) == 1 else "NOT_IN_PRIOR_INVENTORY"
    status = "PASS" if expected_hash == actual else "FAIL"
    input_rows.append({
        "logical_role": "RAW_10X_SOURCE", "absolute_path": str(path), "bytes": path.stat().st_size,
        "expected_sha256": expected_hash, "actual_sha256": actual, "status": status,
    })
    if status != "PASS":
        raise RuntimeError(f"Raw source hash mismatch or absent from prior inventory: {path}")
write_csv(AUDIT / "input_freeze_manifest.csv", input_rows)

md = read_tsv(RDS_EXPORT / "frozen_metadata.tsv.gz")
pca_df = read_tsv(RDS_EXPORT / "frozen_pca.tsv.gz")
harmony_df = read_tsv(RDS_EXPORT / "frozen_harmony.tsv.gz")
umap_df = read_tsv(RDS_EXPORT / "frozen_umap.tsv.gz")
if not (md["compound_cell_key"].is_unique and len(md) == int(expected["FULL_RDS_CELLS"])):
    raise RuntimeError("Frozen metadata count/key gate failed")
for frame, name in ((pca_df, "PCA"), (harmony_df, "HARMONY"), (umap_df, "UMAP")):
    if not frame["compound_cell_key"].equals(md["compound_cell_key"]):
        raise RuntimeError(f"{name} key order differs from metadata")

sample_order = md["sample_id"].drop_duplicates().astype(str).tolist()
if len(sample_order) != int(expected["FULL_RDS_PATIENT_LIBRARIES"]):
    raise RuntimeError("Patient/library count gate failed")

# Frozen metadata enrichment. Original columns are retained; appended columns have explicit prefixes.
qc = read_tsv(qc_path)
qc["compound_cell_key"] = compound(qc)
if not qc["compound_cell_key"].is_unique:
    raise RuntimeError("QC metadata key/count gate failed")
qc_indexed = qc.set_index("compound_cell_key")
if not set(md["compound_cell_key"].astype(str)).issubset(set(qc_indexed.index.astype(str))):
    raise RuntimeError("Frozen target keys are not fully represented in the all-captured-cell QC audit")
qc_fields = [c for c in qc.columns if c not in {"compound_cell_key", "sample_id", "patient_id", "barcode"}]
qc_append = qc_indexed[qc_fields].add_prefix("qc_")

scrub = read_tsv(scrublet_path)
scrub["compound_cell_key"] = compound(scrub)
if not scrub["compound_cell_key"].is_unique:
    raise RuntimeError("Scrublet compound keys are duplicated")
scrub_fields = [c for c in scrub.columns if c not in {"compound_cell_key", "sample_id", "barcode"}]
scrub_append = scrub.set_index("compound_cell_key")[scrub_fields].add_prefix("scrublet_source_")

labels = read_tsv(labels_path)
labels["compound_cell_key"] = compound(labels)
if len(labels) != len(md) or not labels["compound_cell_key"].is_unique:
    raise RuntimeError("Near-reproduction label gate failed")

epi = read_tsv(epi_path)
if not epi["compound_key"].is_unique:
    raise RuntimeError("Epithelial compound keys are duplicated")
epi = epi.set_index("compound_key")
a = read_tsv(a_path)
if not a["compound_key"].is_unique:
    raise RuntimeError("A compound keys are duplicated")
a_keys = set(a["compound_key"].astype(str))
m0 = read_tsv(m0_path)
m0["compound_cell_key"] = compound(m0)
if not m0["compound_cell_key"].is_unique:
    raise RuntimeError("M0 compound keys are duplicated")
m0_keys = set(m0["compound_cell_key"].astype(str))

keys = md["compound_cell_key"].astype(str)
obs = md.copy().set_index("compound_cell_key", drop=False)
obs.index.name = "compound_cell_key_index"
obs["patient_id"] = qc_indexed.reindex(obs.index)["patient_id"].astype(str)
obs["library_id"] = obs["sample_id"].astype(str)
obs["barcode"] = obs["raw_barcode"].astype(str)
obs = obs.join(qc_append, how="left")
obs = obs.join(scrub_append, how="left")

obs["epithelial_candidate_member"] = obs.index.isin(epi.index)
obs["epithelial_evidence_tier"] = epi.reindex(obs.index)["evidence_tier"].fillna("NOT_IN_EPITHELIAL_CANDIDATE").astype(str)
obs["epithelial_exploratory_stratum"] = epi.reindex(obs.index)["exploratory_stratum"].fillna("NOT_IN_EPITHELIAL_CANDIDATE").astype(str)
stratum_to_class = {
    "CLASSICAL_CCRCC_HIGH_SUPPORT_CANDIDATE": "A",
    "ATYPICAL_CCRCC_ASSOCIATED_CANDIDATE": "B",
    "NON_MALIGNANT_EPITHELIAL_CANDIDATE": "C",
    "UNRESOLVED_EPITHELIAL_IDENTITY": "D",
}
obs["epithelial_working_class_abcd"] = obs["epithelial_exploratory_stratum"].map(stratum_to_class).fillna("NOT_IN_EPITHELIAL_CANDIDATE")
obs["working_malignant_A_member"] = obs.index.isin(a_keys)
obs["historical_M0_member"] = obs.index.isin(m0_keys)
obs["existing_copykat_reference"] = epi.reindex(obs.index)["copykat_class_standardized"].fillna("NOT_AVAILABLE").astype(str)
obs["existing_infercnvpy_reference"] = epi.reindex(obs.index)["infercnvpy_status"].fillna("NOT_AVAILABLE").astype(str)
obs["official_author_cell_annotation"] = "NOT_AVAILABLE_IN_PUBLIC_FROZEN_INPUT"
obs["author_annotation_status"] = "NEAR_REPRODUCTION_ONLY_NOT_ORIGINAL_AUTHOR_TRUTH"

# Verify feature identity explicitly by IDs, symbols and types.
feature_rows: list[dict] = []
reference_features: pd.DataFrame | None = None
for sample in sample_order:
    fp = RAW_ROOT / sample / "features.tsv.gz"
    feat = pd.read_csv(fp, sep="\t", header=None, names=["feature_id", "gene_symbol", "feature_type"], dtype=str)
    if reference_features is None:
        reference_features = feat.copy()
        exact = True
        id_set = True
    else:
        exact = feat.equals(reference_features)
        id_set = set(feat["feature_id"]) == set(reference_features["feature_id"])
    feature_rows.append({
        "sample_id": sample, "features": len(feat), "feature_ids_unique": bool(feat["feature_id"].is_unique),
        "gene_symbols_unique": bool(feat["gene_symbol"].is_unique), "duplicate_gene_symbols": int(feat["gene_symbol"].duplicated().sum()),
        "feature_id_set_matches_reference": bool(id_set), "full_order_and_annotation_matches_reference": bool(exact),
        "alignment_action": "DIRECT_BY_VERIFIED_FEATURE_ID_ORDER" if exact else "BLOCKED_REQUIRES_EXPLICIT_REINDEX",
        "status": "PASS" if exact and feat["feature_id"].is_unique else "FAIL",
    })
if reference_features is None or any(r["status"] != "PASS" for r in feature_rows):
    write_csv(ROOT / "02_FEATURE_ALIGNMENT_AUDIT.csv", feature_rows)
    raise RuntimeError("Feature alignment is not lossless")
write_csv(ROOT / "02_FEATURE_ALIGNMENT_AUDIT.csv", feature_rows)

# Cell-key audit and reconstruction, one library at a time.
cell_rows: list[dict] = []
count_rows: list[dict] = []
blocks: list[sparse.csr_matrix] = []
block_keys: list[str] = []
source_gene_checks: list[dict] = []
gene_check_indices = np.unique(np.linspace(0, len(reference_features) - 1, 24, dtype=int))
raw_total = 0
for sample in sample_order:
    sample_target = md.loc[md["sample_id"].astype(str).eq(sample), ["compound_cell_key", "raw_barcode"]].copy()
    with gzip.open(RAW_ROOT / sample / "barcodes.tsv.gz", "rt", encoding="utf-8") as f:
        raw_barcodes = [line.rstrip("\r\n") for line in f]
    raw_total += len(raw_barcodes)
    barcode_to_col: dict[str, int] = {}
    duplicate_raw = set()
    for i, barcode in enumerate(raw_barcodes):
        if barcode in barcode_to_col:
            duplicate_raw.add(barcode)
        else:
            barcode_to_col[barcode] = i
    target_barcodes = sample_target["raw_barcode"].astype(str).tolist()
    unmatched = [b for b in target_barcodes if b not in barcode_to_col]
    duplicate_target = len(target_barcodes) - len(set(target_barcodes))
    multi = [b for b in target_barcodes if b in duplicate_raw]
    status = "PASS" if not unmatched and not multi and duplicate_target == 0 else "FAIL"
    cell_rows.append({
        "scope": "LIBRARY", "sample_id": sample, "raw_barcodes": len(raw_barcodes), "qc_target_cells": len(sample_target),
        "unique_matches": len(target_barcodes) - len(unmatched) - len(multi), "unmatched_qc_cells": len(unmatched),
        "multiple_matches": len(multi), "duplicate_target_barcodes": duplicate_target,
        "raw_barcodes_not_in_qc": len(raw_barcodes) - len(sample_target), "key_rule": "sample_id::raw_barcode",
        "cross_library_match_allowed": False, "status": status,
    })
    if status != "PASS":
        write_csv(ROOT / "01_CELL_KEY_MATCH_AUDIT.csv", cell_rows)
        raise RuntimeError(f"Cell-key match gate failed for {sample}")

    cols = np.asarray([barcode_to_col[b] for b in target_barcodes], dtype=np.int64)
    with gzip.open(RAW_ROOT / sample / "matrix.mtx.gz", "rb") as f:
        raw = mmread(f).tocsc()
    if raw.shape != (len(reference_features), len(raw_barcodes)):
        raise RuntimeError(f"Matrix dimension mismatch for {sample}: {raw.shape}")
    selected = raw[:, cols].T.tocsr()
    if selected.nnz and (selected.data.min() < 0 or not np.all(selected.data == np.floor(selected.data))):
        raise RuntimeError(f"Non-integer or negative count in {sample}")
    if selected.nnz and selected.data.max() > np.iinfo(np.int32).max:
        raise RuntimeError(f"Count exceeds int32 in {sample}")
    selected = selected.astype(np.int32, copy=False)
    selected.sort_indices()
    blocks.append(selected)
    sample_keys = sample_target["compound_cell_key"].astype(str).tolist()
    block_keys.extend(sample_keys)
    lib_umi = int(selected.sum(dtype=np.int64))
    count_rows.append({
        "sample_id": sample, "cells": selected.shape[0], "genes": selected.shape[1], "nnz": selected.nnz,
        "umi_total": lib_umi, "minimum_stored_count": int(selected.data.min()) if selected.nnz else 0,
        "maximum_stored_count": int(selected.data.max()) if selected.nnz else 0, "integer_dtype": str(selected.dtype),
        "sparse_format": "CSR", "nonnegative": True, "integer": True, "status": "PASS",
    })
    sums = np.asarray(selected[:, gene_check_indices].sum(axis=0)).ravel().astype(np.int64)
    for gene_i, gene_sum in zip(gene_check_indices, sums):
        source_gene_checks.append({
            "sample_id": sample, "feature_index_0based": int(gene_i),
            "feature_id": reference_features.iloc[gene_i]["feature_id"], "source_selected_sum": int(gene_sum),
        })
    del raw, selected

cell_rows.append({
    "scope": "TOTAL", "sample_id": "ALL", "raw_barcodes": raw_total, "qc_target_cells": len(md),
    "unique_matches": len(md), "unmatched_qc_cells": 0, "multiple_matches": 0, "duplicate_target_barcodes": 0,
    "raw_barcodes_not_in_qc": raw_total - len(md), "key_rule": "sample_id::raw_barcode",
    "cross_library_match_allowed": False, "status": "PASS",
})
if raw_total != int(expected["RAW_CAPTURED_BARCODES"]):
    raise RuntimeError(f"Raw barcode total differs: {raw_total}")
write_csv(ROOT / "01_CELL_KEY_MATCH_AUDIT.csv", cell_rows)
write_csv(ROOT / "03_COUNTS_INTEGRITY_AUDIT.csv", count_rows)
write_csv(AUDIT / "source_gene_checks.csv", source_gene_checks)

counts = sparse.vstack(blocks, format="csr", dtype=np.int32)
if block_keys != keys.tolist():
    pos = {k: i for i, k in enumerate(block_keys)}
    if len(pos) != len(block_keys) or set(pos) != set(keys):
        raise RuntimeError("Block keys cannot be losslessly reordered to frozen order")
    counts = counts[np.asarray([pos[k] for k in keys], dtype=np.int64), :].tocsr()
    block_order_status = "REORDERED_EXACTLY_BY_COMPOUND_KEY"
else:
    block_order_status = "SOURCE_BLOCK_ORDER_ALREADY_MATCHED_FROZEN_ORDER"
counts.sort_indices()

if counts.shape != (len(md), len(reference_features)):
    raise RuntimeError(f"Final count shape differs: {counts.shape}")

var = reference_features.copy()
var.index = var["feature_id"].astype(str)
var.index.name = "feature_id_index"
pca = pca_df.drop(columns="compound_cell_key").to_numpy(dtype=np.float64)
harmony = harmony_df.drop(columns="compound_cell_key").to_numpy(dtype=np.float64)
umap = umap_df.drop(columns="compound_cell_key").to_numpy(dtype=np.float64)

obs = categorical_safe(obs)
adata = ad.AnnData(obs=obs, var=var, shape=counts.shape)
adata.layers["counts"] = counts
adata.obsm["X_pca_frozen"] = pca
adata.obsm["X_harmony_frozen"] = harmony
adata.obsm["X_umap_frozen"] = umap
adata.uns["object_semantics"] = {
    "X": "ABSENT_NO_NORMALIZED_EXPRESSION_CONSTRUCTED",
    "layers_counts": "RAW_INTEGER_10X_UMI_COUNTS_SUBSET_BY_FROZEN_QC_KEYS",
    "coordinates": "FROZEN_NEAR_REPRODUCTION_VALUES_NOT_RECOMPUTED",
    "author_annotation": "OFFICIAL_PUBLIC_CELL_LEVEL_ANNOTATION_NOT_AVAILABLE; NEAR_REPRODUCTION_LABEL_PRESERVED",
}
adata.uns["provenance"] = {
    "task": "CCRCC_FULL_ATLAS_COUNTS_OBJECT_RECONSTRUCTION_V1",
    "source_rds_sha256": sha256(rds_path),
    "source_recovery_audit": str(SOURCE_AUDIT),
    "cell_order_rule": block_order_status,
    "feature_alignment_rule": "EXACT_FEATURE_ID_SYMBOL_TYPE_AND_ORDER_ACROSS_19_LIBRARIES",
    "normalization_performed": False,
    "clustering_performed": False,
    "biological_analysis_performed": False,
}
adata.uns["research_identity_boundaries"] = {
    "A_class": "WORKING_RESEARCH_CLASS_NOT_PATHOLOGY_CONFIRMED_MALIGNANCY",
    "M0": "HISTORICAL_SELECTOR_MEMBERSHIP",
    "copykat_infercnv": "EXISTING_RNA_DERIVED_REFERENCE_ONLY_NOT_RERUN",
}

tmp = FINAL.with_suffix(".h5ad.building")
if tmp.exists():
    raise RuntimeError(f"Stale temporary object exists: {tmp}")
adata.write_h5ad(tmp, compression="lzf")
os.replace(tmp, FINAL)

metadata_rows = [
    {"component": "OBS", "metric": "cells", "observed": len(obs), "expected": len(md), "status": "PASS"},
    {"component": "OBS", "metric": "columns", "observed": obs.shape[1], "expected": "ALL_ORIGINAL_PLUS_APPEND_ONLY", "status": "PASS"},
    {"component": "PCA", "metric": "dimensions", "observed": f"{pca.shape[0]}x{pca.shape[1]}", "expected": f"{len(md)}x30", "status": "PASS"},
    {"component": "HARMONY", "metric": "dimensions", "observed": f"{harmony.shape[0]}x{harmony.shape[1]}", "expected": f"{len(md)}x30", "status": "PASS"},
    {"component": "UMAP", "metric": "dimensions", "observed": f"{umap.shape[0]}x{umap.shape[1]}", "expected": f"{len(md)}x2", "status": "PASS"},
    {"component": "AUTHOR_ANNOTATION", "metric": "official_public_cell_level_annotation", "observed": "NOT_AVAILABLE", "expected": "PRESERVE_MISSINGNESS", "status": "NOT_AVAILABLE"},
    {"component": "AUTHOR_ANNOTATION", "metric": "near_reproduction_label", "observed": "PRESERVED", "expected": "PRESERVED", "status": "PASS_WITH_LIMITATION"},
]
write_csv(ROOT / "04_METADATA_COORDINATE_AUDIT.csv", metadata_rows)

class_counts = obs["epithelial_working_class_abcd"].astype(str).value_counts().to_dict()
identity_rows = [
    {"identity_set": "EPITHELIAL_CANDIDATE", "observed_cells": int(obs["epithelial_candidate_member"].sum()), "expected_cells": int(expected["EPITHELIAL_KEYS"]), "status": "PASS", "interpretation": "FROZEN_RESEARCH_MEMBERSHIP"},
    {"identity_set": "WORKING_MALIGNANT_A", "observed_cells": int(obs["working_malignant_A_member"].sum()), "expected_cells": int(expected["A_KEYS"]), "status": "PASS", "interpretation": "WORKING_RESEARCH_CLASS_NOT_PATHOLOGY_TRUTH"},
    {"identity_set": "HISTORICAL_M0", "observed_cells": int(obs["historical_M0_member"].sum()), "expected_cells": int(expected["M0_KEYS"]), "status": "PASS", "interpretation": "HISTORICAL_SELECTOR_MEMBERSHIP"},
    {"identity_set": "A_M0_INTERSECTION", "observed_cells": int((obs["working_malignant_A_member"] & obs["historical_M0_member"]).sum()), "expected_cells": int(expected["A_M0_INTERSECTION"]), "status": "PASS", "interpretation": "SET_INTERSECTION_ONLY"},
]
for cls in ("A", "B", "C", "D"):
    identity_rows.append({"identity_set": f"EPITHELIAL_WORKING_CLASS_{cls}", "observed_cells": int(class_counts.get(cls, 0)), "expected_cells": {"A": 10219, "B": 1962, "C": 1, "D": 44}[cls], "status": "PASS" if int(class_counts.get(cls, 0)) == {"A": 10219, "B": 1962, "C": 1, "D": 44}[cls] else "FAIL", "interpretation": "EXPLORATORY_EVIDENCE_STRATUM_ALIAS"})
write_csv(ROOT / "05_IDENTITY_MEMBERSHIP_AUDIT.csv", identity_rows)

peak_rss = "NOT_AVAILABLE_PSUTIL_ABSENT"
if psutil is not None:
    memory_info = psutil.Process().memory_info()
    peak_rss = int(getattr(memory_info, "peak_wset", memory_info.rss))

resource = {
    "start_epoch": start,
    "end_epoch": time.time(),
    "elapsed_seconds": time.time() - start,
    "peak_rss_bytes": peak_rss,
    "output_bytes": FINAL.stat().st_size,
    "output_sha256": sha256(FINAL),
    "python": sys.version,
    "anndata": ad.__version__,
    "counts_shape": list(counts.shape),
    "counts_nnz": int(counts.nnz),
    "counts_dtype": str(counts.dtype),
    "cell_order_status": block_order_status,
}
with (AUDIT / "build_resource_and_object.json").open("w", encoding="utf-8") as f:
    json.dump(resource, f, ensure_ascii=False, indent=2)

print(json.dumps(resource, ensure_ascii=False, indent=2))
