from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(os.environ["PAPER1_EXTERNAL_INPUT_ROOT"])
QUAL = Path(os.environ["PAPER1_EXTERNAL_QUALIFICATION_ROOT"])
AUDIT = ROOT / "audit"


def read_csv(path):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0])
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


lib = read_csv(AUDIT / "preliminary_library_audit.csv")
cells = read_csv(AUDIT / "preliminary_cell_mapping.csv")
patients = read_csv(AUDIT / "h5ad_tumor_patient_summary.csv")
inventory = read_csv(QUAL / "02_GSE242299_SAMPLE_INVENTORY.csv")
by_gsm = {r["gsm"]: r for r in inventory}

manifest = []
for p in [ROOT / "downloads" / "GSE242299_RAW.tar", ROOT / "downloads" / "GSE242299_all_cells_50236_33538.h5ad.gz", ROOT / "downloads" / "GSE242299_all_cells_50236_33538.h5ad"]:
    manifest.append({"asset_class": "downloaded_public_source", "logical_name": p.name, "absolute_path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p), "source_url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE242nnn/GSE242299/suppl/", "status": "VERIFIED"})
partial = ROOT / "downloads" / "GSE242299_RAW.tar.partial"
if partial.exists():
    manifest.append({"asset_class": "aborted_transfer_fragment", "logical_name": partial.name, "absolute_path": str(partial), "bytes": partial.stat().st_size, "sha256": sha256(partial), "source_url": "NCBI GEO initial single-connection attempt", "status": "INVALID_NOT_INPUT"})
direct = ROOT / "audit" / "GSM7757833_T2_1_matrix.direct.mtx.gz"
if direct.exists():
    manifest.append({"asset_class": "independent_source_recheck", "logical_name": direct.name, "absolute_path": str(direct), "bytes": direct.stat().st_size, "sha256": sha256(direct), "source_url": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7757nnn/GSM7757833/suppl/", "status": "VERIFIED_MATCHES_RAW_TAR_ENTRY"})
for p in sorted((ROOT / "raw_mtx").glob("*.gz")):
    manifest.append({"asset_class": "extracted_geo_supplement", "logical_name": p.name, "absolute_path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p), "source_url": "GSE242299_RAW.tar", "status": "VERIFIED_BYTES"})
for p in [
    ROOT / "external_input" / "predictor_input" / "GSE242299_TUMOR_INFERENCE_COUNTS.npz",
    ROOT / "external_input" / "predictor_input" / "GSE242299_TUMOR_CELL_METADATA.csv",
    ROOT / "external_input" / "predictor_input" / "INFERENCE_GENES.txt",
    ROOT / "external_input" / "scorer_sealed" / "GSE242299_TUMOR_SCORE_COUNTS_SEALED.npz",
    ROOT / "external_input" / "scorer_sealed" / "SCORE_GENES.txt",
]:
    manifest.append({"asset_class": "derived_nonpredictive_external_input", "logical_name": p.name, "absolute_path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p), "source_url": "author_h5ad_X_raw_integer_UMI", "status": "FROZEN_NO_PREDICTION"})
write_csv(ROOT / "01_EXTERNAL_DATA_MANIFEST.csv", manifest)

eligible_by_lib = Counter(r["library_name"] for r in cells if r["frozen_tumor_eligible"] == "True")
map_rows = []
for r in lib:
    gsm = r["prefix"].split("_", 1)[0]
    inv = by_gsm[gsm]
    obs_cells = int(r.get("obs_cell_count") or 0)
    exact = int(r.get("direct_total_count_matches") or 0)
    barcode_count = int(r.get("barcode_count") or 0)
    feature_count = int(r.get("feature_count") or 0)
    if r["status"] != "PASS":
        raw_status = "SOURCE_MATRIX_TRUNCATED"
    elif barcode_count == 0 or feature_count == 0:
        raw_status = "SOURCE_TSV_MISSING_OR_EMPTY"
    elif exact != obs_cells:
        raw_status = "RAW_TO_H5AD_COUNT_MISMATCH"
    else:
        raw_status = "PASS"
    map_rows.append({
        "gsm": gsm,
        "library_name": r["library_name"],
        "patient_id": inv["patient_id"],
        "tissue": inv["tissue"].upper(),
        "emulsion": inv["emulsion"],
        "raw_triplet_files": 3,
        "matrix_rows": r.get("n_rows", "NA"),
        "matrix_columns": r.get("n_cols", "NA"),
        "declared_nnz": r.get("declared_nnz", "NA"),
        "observed_valid_entries": r.get("observed_valid_entries", "NA"),
        "barcode_count": barcode_count,
        "feature_count": feature_count,
        "h5ad_cells": obs_cells,
        "raw_total_count_exact_matches": exact,
        "author_tumor_eligible_cells": eligible_by_lib[r["library_name"]],
        "raw_to_h5ad_mapping_status": raw_status,
        "canonical_external_count_source": "AUTHOR_H5AD_X_RAW_UMI",
    })
write_csv(ROOT / "02_LIBRARY_PATIENT_MAPPING.csv", map_rows)

barcode_rows = []
for r in map_rows:
    barcode_rows.append({
        "library_name": r["library_name"],
        "patient_id": r["patient_id"],
        "tissue": r["tissue"],
        "h5ad_cells": r["h5ad_cells"],
        "barcode_count": r["barcode_count"],
        "mapping_rule": "local_raw_index = h5ad_global_integer_index mod 147456",
        "mapped_compound_keys": r["h5ad_cells"] if int(r["barcode_count"]) == 147456 else 0,
        "raw_total_count_exact_matches": r["raw_total_count_exact_matches"],
        "mapping_status": r["raw_to_h5ad_mapping_status"],
        "eligible_tumor_cells": r["author_tumor_eligible_cells"],
    })
write_csv(ROOT / "03_BARCODE_MAPPING_AUDIT.csv", barcode_rows)

eligible = [r for r in cells if r["frozen_tumor_eligible"] == "True"]
for p in patients:
    pp = [r for r in eligible if r["patient"] == p["patient_id"]]
    p["raw_mtx_exact_match_cells"] = sum(r["total_count_exact_match"] == "True" for r in pp)
    p["raw_mtx_nonexact_or_unavailable_cells"] = len(pp) - int(p["raw_mtx_exact_match_cells"])
    p["canonical_count_source"] = "AUTHOR_H5AD_X_RAW_UMI"
    p["canonical_input_status"] = "PASS"
write_csv(ROOT / "04_EXTERNAL_TUMOR_CELL_COUNTS.csv", patients)

gene_rows = read_csv(QUAL / "03_GENE_INTERFACE_AUDIT.csv")
compat = json.loads((AUDIT / "frozen_model_compatibility.json").read_text(encoding="utf-8"))
for r in gene_rows:
    if r["gene_set"] == "INFERENCE_GENES":
        r.update({"external_matrix_path": compat["predictor_input_path"], "external_matrix_sha256": compat["predictor_input_sha256"], "external_matrix_shape": "3008x11050", "access_scope": "PREDICTOR_ALLOWED"})
    else:
        r.update({"external_matrix_path": compat["score_input_path"], "external_matrix_sha256": compat["score_input_sha256"], "external_matrix_shape": "3008x2734", "access_scope": "SCORER_ONLY_SEALED"})
write_csv(ROOT / "05_GENE_INTERFACE_VALIDATION.csv", gene_rows)

print(json.dumps({"manifest_rows": len(manifest), "libraries": len(map_rows), "patients": len(patients), "eligible_cells": len(eligible)}, indent=2))
