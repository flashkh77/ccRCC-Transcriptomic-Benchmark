from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(os.environ["PAPER1_EXTERNAL_INPUT_ROOT"])
RAW = ROOT / "raw_mtx"
H5AD = ROOT / "downloads" / "GSE242299_all_cells_50236_33538.h5ad"
AUDIT = ROOT / "audit"
AUDIT.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest().upper()


def decode(v):
    return v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)


def read_gz_lines(path: Path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            yield line.rstrip("\r\n")


def load_obs():
    with h5py.File(H5AD, "r") as f:
        obs = f["obs"]
        cats = obs["__categories"]

        def categorical(name):
            values = np.asarray([decode(x) for x in cats[name][:]], dtype=object)
            return values[obs[name][:]]

        def text(name):
            return np.asarray([decode(x) for x in obs[name][:]], dtype=object)

        result = {
            "row": np.arange(obs["_index"].shape[0], dtype=np.int64),
            "raw_index": np.asarray([int(x) for x in text("_index")], dtype=np.int64),
            "library_name": categorical("library_name"),
            "patient": categorical("patient"),
            "sample": categorical("sample"),
            "tissue": categorical("tissue"),
            "broad_cell_type": categorical("broad_cell_type"),
            "cell_type": categorical("cell_type"),
            "total_counts": np.asarray([float(x) for x in text("total_counts")], dtype=float),
        }
        x = f["X"]
        data = x["data"]
        take = min(data.shape[0], 1_000_000)
        sample = data[:take]
        result["h5ad_summary"] = {
            "n_obs": int(obs["_index"].shape[0]),
            "n_vars": int(f["var"]["_index"].shape[0]),
            "x_encoding_type": decode(x.attrs.get("encoding-type", "NA")),
            "x_shape": [int(v) for v in x.attrs["shape"]],
            "x_data_dtype": str(data.dtype),
            "x_sample_min": float(np.min(sample)),
            "x_sample_max": float(np.max(sample)),
            "x_sample_noninteger_fraction": float(np.mean(np.abs(sample - np.rint(sample)) > 1e-8)),
            "obs_columns": sorted([k for k in obs.keys() if k != "__categories"]),
        }
    return result


def audit_matrix(path: Path, obs_indices: np.ndarray, obs_totals: np.ndarray):
    malformed = []
    negative = 0
    noninteger = 0
    out_of_bounds = 0
    declared = None
    entries = 0
    sums = None
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            parts = line.split()
            if declared is None:
                if len(parts) != 3:
                    malformed.append({"line": line_no, "content": line[:120]})
                    break
                nrow, ncol, nnz = map(int, parts)
                declared = (nrow, ncol, nnz)
                sums = np.zeros(ncol, dtype=np.int64)
                continue
            if len(parts) != 3:
                if len(malformed) < 20:
                    malformed.append({"line": line_no, "content": line[:120]})
                continue
            try:
                r = int(parts[0])
                c = int(parts[1])
                v = int(parts[2])
            except ValueError:
                noninteger += 1
                continue
            entries += 1
            if v < 0:
                negative += 1
            if r < 1 or r > nrow or c < 1 or c > ncol:
                out_of_bounds += 1
            else:
                sums[c - 1] += v
    if declared is None:
        return {"status": "INVALID_HEADER", "malformed": malformed}
    # The author concatenated fixed-width 147,456-column libraries before QC
    # and preserved that global integer index in obs._index.  The local raw
    # column is therefore the global index modulo the library width.
    local_indices = np.mod(obs_indices, declared[1])
    valid_idx = (local_indices >= 0) & (local_indices < declared[1])
    direct = np.zeros(obs_indices.shape[0], dtype=float)
    direct[:] = np.nan
    direct[valid_idx] = sums[local_indices[valid_idx]]
    alt_idx = local_indices - 1
    valid_alt = (alt_idx >= 0) & (alt_idx < declared[1])
    alt = np.zeros(obs_indices.shape[0], dtype=float)
    alt[:] = np.nan
    alt[valid_alt] = sums[alt_idx[valid_alt]]
    direct_match = np.isclose(direct, obs_totals, rtol=0, atol=1e-8)
    alt_match = np.isclose(alt, obs_totals, rtol=0, atol=1e-8)
    complete = entries == declared[2] and not malformed and negative == 0 and noninteger == 0 and out_of_bounds == 0
    return {
        "status": "PASS" if complete else "FAIL",
        "n_rows": declared[0],
        "n_cols": declared[1],
        "declared_nnz": declared[2],
        "observed_valid_entries": entries,
        "entry_deficit": declared[2] - entries,
        "malformed_line_count": len(malformed),
        "malformed_examples": malformed,
        "negative_value_count": negative,
        "noninteger_value_count": noninteger,
        "out_of_bounds_count": out_of_bounds,
        "obs_cell_count": int(obs_indices.shape[0]),
        "direct_index_in_bounds": int(np.sum(valid_idx)),
        "direct_total_count_matches": int(np.sum(direct_match)),
        "alternative_minus1_matches": int(np.sum(alt_match)),
        "mapping_rule": "h5ad_global_index_mod_library_width_is_zero_based_raw_column_index" if np.sum(direct_match) >= np.sum(alt_match) else "UNRESOLVED",
        "global_index_block_count": int(len(set((obs_indices // declared[1]).tolist()))),
        "raw_sums_direct": direct,
    }


def main():
    obs = load_obs()
    lib_names = sorted(set(obs["library_name"].tolist()))
    prefixes = {}
    for matrix in RAW.glob("*_matrix.mtx.gz"):
        prefix = matrix.name[: -len("_matrix.mtx.gz")]
        library_name = prefix.split("_", 1)[1]
        prefixes[library_name] = prefix

    rows = []
    mapping_rows = []
    cell_records = []
    feature_hashes = {}
    for lib in lib_names:
        prefix = prefixes.get(lib)
        if prefix is None:
            rows.append({"library_name": lib, "status": "MISSING_FILE_TRIPLET"})
            continue
        matrix = RAW / f"{prefix}_matrix.mtx.gz"
        barcodes = RAW / f"{prefix}_barcodes.tsv.gz"
        features = RAW / f"{prefix}_features.tsv.gz"
        lib_mask = obs["library_name"] == lib
        lib_rows = np.where(lib_mask)[0]
        idx = obs["raw_index"][lib_rows]
        totals = obs["total_counts"][lib_rows]
        result = audit_matrix(matrix, idx, totals)
        barcodes_list = list(read_gz_lines(barcodes))
        feature_lines = list(read_gz_lines(features))
        feature_digest = hashlib.sha256(("\n".join(feature_lines) + "\n").encode()).hexdigest().upper()
        feature_hashes[lib] = feature_digest
        r = {
            "library_name": lib,
            "prefix": prefix,
            "matrix_path": str(matrix),
            "matrix_bytes": matrix.stat().st_size,
            "matrix_sha256": sha256(matrix),
            "barcodes_path": str(barcodes),
            "barcodes_bytes": barcodes.stat().st_size,
            "barcodes_sha256": sha256(barcodes),
            "barcode_count": len(barcodes_list),
            "features_path": str(features),
            "features_bytes": features.stat().st_size,
            "features_sha256": sha256(features),
            "feature_count": len(feature_lines),
            "feature_content_sha256": feature_digest,
        }
        for key, value in result.items():
            if key not in {"raw_sums_direct", "malformed_examples"}:
                r[key] = value
        r["malformed_examples_json"] = json.dumps(result.get("malformed_examples", []), ensure_ascii=False)
        rows.append(r)

        raw_sums = result.get("raw_sums_direct")
        for local_pos, h5_row in enumerate(lib_rows):
            raw_index = int(obs["raw_index"][h5_row])
            local_index = raw_index % len(barcodes_list) if barcodes_list else -1
            barcode = barcodes_list[local_index] if 0 <= local_index < len(barcodes_list) else "NA"
            raw_sum = raw_sums[local_pos] if raw_sums is not None else np.nan
            tumor = (
                obs["tissue"][h5_row] == "Tumor"
                and obs["patient"][h5_row] in {f"P{i}" for i in range(2, 10)}
                and obs["broad_cell_type"][h5_row] == "Tumor"
                and obs["cell_type"][h5_row] in {"Tumor cells 1", "Tumor cells 2", "Tumor cells 3"}
            )
            mapping_rows.append({
                "h5ad_row": int(h5_row),
                "library_name": lib,
                "raw_zero_based_index": raw_index,
                "raw_local_zero_based_index": local_index,
                "barcode": barcode,
                "compound_key": f"{lib}::{barcode}",
                "patient": obs["patient"][h5_row],
                "sample": obs["sample"][h5_row],
                "tissue": obs["tissue"][h5_row],
                "broad_cell_type": obs["broad_cell_type"][h5_row],
                "cell_type": obs["cell_type"][h5_row],
                "author_total_counts": float(obs["total_counts"][h5_row]),
                "raw_total_counts": None if np.isnan(raw_sum) else int(raw_sum),
                "total_count_exact_match": False if np.isnan(raw_sum) else bool(np.isclose(raw_sum, obs["total_counts"][h5_row], rtol=0, atol=1e-8)),
                "frozen_tumor_eligible": tumor,
                "library_matrix_status": result.get("status", "FAIL"),
            })

    with (AUDIT / "preliminary_library_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    with (AUDIT / "preliminary_cell_mapping.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = list(mapping_rows[0])
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(mapping_rows)

    eligible = [r for r in mapping_rows if r["frozen_tumor_eligible"]]
    patient_summary = []
    for patient in [f"P{i}" for i in range(2, 10)]:
        pr = [r for r in eligible if r["patient"] == patient]
        valid = [r for r in pr if r["library_matrix_status"] == "PASS" and r["raw_total_counts"] is not None]
        umi = np.asarray([r["raw_total_counts"] for r in valid], dtype=float)
        patient_summary.append({
            "patient": patient,
            "eligible_author_tumor_cells": len(pr),
            "cells_from_integrity_pass_libraries": len(valid),
            "cells_from_failed_libraries": len(pr) - len(valid),
            "umi_min": None if umi.size == 0 else int(np.min(umi)),
            "umi_median": None if umi.size == 0 else float(np.median(umi)),
            "umi_mean": None if umi.size == 0 else float(np.mean(umi)),
            "umi_max": None if umi.size == 0 else int(np.max(umi)),
            "status": "PASS" if len(pr) == len(valid) and len(pr) > 0 else "BLOCKED_BY_LIBRARY_INTEGRITY",
        })
    with (AUDIT / "preliminary_patient_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(patient_summary[0]))
        w.writeheader()
        w.writerows(patient_summary)

    summary = {
        "h5ad": obs["h5ad_summary"],
        "library_count_h5ad": len(lib_names),
        "library_count_raw": len(prefixes),
        "file_triplet_count": len(list(RAW.glob("*.gz"))) // 3,
        "matrix_pass_count": sum(r.get("status") == "PASS" for r in rows),
        "matrix_fail_count": sum(r.get("status") != "PASS" for r in rows),
        "all_features_identical": len(set(feature_hashes.values())) == 1,
        "eligible_tumor_cells": len(eligible),
        "eligible_compound_keys_unique": len({r["compound_key"] for r in eligible}) == len(eligible),
        "eligible_patients": sorted({r["patient"] for r in eligible}),
        "h5ad_sha256": sha256(H5AD),
    }
    (AUDIT / "preliminary_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
