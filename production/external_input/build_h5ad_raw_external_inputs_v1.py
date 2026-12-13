from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse


ROOT = Path(os.environ["PAPER1_EXTERNAL_INPUT_ROOT"])
H5AD = ROOT / "downloads" / "GSE242299_all_cells_50236_33538.h5ad"
INFERENCE_LIST = Path(os.environ["PAPER1_INFERENCE_GENES"])
SCORE_LIST = Path(os.environ["PAPER1_SCORE_GENES"])
CHECKPOINT = Path(os.environ["PAPER1_R128_REFERENCE"])
PRED_DIR = ROOT / "external_input" / "predictor_input"
SCORE_DIR = ROOT / "external_input" / "scorer_sealed"
AUDIT = ROOT / "audit"
PRED_DIR.mkdir(parents=True, exist_ok=True)
SCORE_DIR.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


def dec(x):
    return x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)


def genes(path: Path):
    return [x.strip() for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def build_mapping(source_symbols, target):
    target_pos = {g.upper(): j for j, g in enumerate(target)}
    out = np.full(len(source_symbols), -1, dtype=np.int32)
    for i, g in enumerate(source_symbols):
        j = target_pos.get(g.upper())
        if j is not None:
            out[i] = j
    return out


def rows_to_csr(x, selected_rows, source_to_target, n_target):
    data_out, indices_out, indptr_out = [], [], [0]
    data = x["data"]
    indices = x["indices"]
    indptr = x["indptr"][:]
    for r in selected_rows:
        lo, hi = int(indptr[r]), int(indptr[r + 1])
        vals = data[lo:hi]
        src = indices[lo:hi]
        dst = source_to_target[src]
        keep = dst >= 0
        if np.any(keep):
            agg = np.bincount(dst[keep], weights=vals[keep], minlength=n_target)
            nz = np.flatnonzero(agg)
            data_out.extend(np.rint(agg[nz]).astype(np.int32).tolist())
            indices_out.extend(nz.astype(np.int32).tolist())
        indptr_out.append(len(data_out))
    return sparse.csr_matrix(
        (np.asarray(data_out, dtype=np.int32), np.asarray(indices_out, dtype=np.int32), np.asarray(indptr_out, dtype=np.int64)),
        shape=(len(selected_rows), n_target),
    )


with h5py.File(H5AD, "r") as f:
    obs = f["obs"]
    cats = obs["__categories"]
    cat = lambda k: np.asarray([dec(x) for x in cats[k][:]], dtype=object)[obs[k][:]]
    txt = lambda k: np.asarray([dec(x) for x in obs[k][:]], dtype=object)
    patient = cat("patient")
    sample = cat("sample")
    tissue = cat("tissue")
    library = cat("library_name")
    broad = cat("broad_cell_type")
    cell_type = cat("cell_type")
    global_index = np.asarray([int(x) for x in txt("_index")], dtype=np.int64)
    author_total = np.asarray([float(x) for x in txt("total_counts")], dtype=float)
    source_symbols = [dec(x) for x in f["var"]["_index"][:]]
    x = f["X"]
    data = x["data"]
    indices = x["indices"]
    indptr = x["indptr"][:]

    integrity = {
        "n_obs": int(len(patient)),
        "n_vars": int(len(source_symbols)),
        "nnz": int(data.shape[0]),
        "data_dtype": str(data.dtype),
        "indices_dtype": str(indices.dtype),
        "indptr_dtype": str(indptr.dtype),
        "indptr_monotonic": bool(np.all(np.diff(indptr.astype(np.int64)) >= 0)),
        "indptr_start_zero": bool(indptr[0] == 0),
        "indptr_end_equals_nnz": bool(indptr[-1] == data.shape[0]),
    }
    finite = True
    nonnegative = True
    integer = True
    dmin, dmax = np.inf, -np.inf
    for lo in range(0, data.shape[0], 5_000_000):
        v = data[lo : min(lo + 5_000_000, data.shape[0])]
        finite &= bool(np.all(np.isfinite(v)))
        nonnegative &= bool(np.all(v >= 0))
        integer &= bool(np.all(np.abs(v - np.rint(v)) <= 1e-8))
        dmin = min(dmin, float(np.min(v)))
        dmax = max(dmax, float(np.max(v)))
    integrity.update({"all_finite": finite, "all_nonnegative": nonnegative, "all_integer_valued": integer, "data_min": dmin, "data_max": dmax})

    row_sums = np.zeros(len(patient), dtype=np.int64)
    for r in range(len(patient)):
        row_sums[r] = int(np.rint(np.sum(data[int(indptr[r]) : int(indptr[r + 1])], dtype=np.float64)))
    integrity["row_sum_matches_author_total"] = int(np.sum(np.isclose(row_sums, author_total, rtol=0, atol=1e-8)))
    integrity["row_sum_mismatch_count"] = int(len(patient) - integrity["row_sum_matches_author_total"])

    eligible = np.where(
        (tissue == "Tumor")
        & np.isin(patient, [f"P{i}" for i in range(2, 10)])
        & (broad == "Tumor")
        & np.isin(cell_type, ["Tumor cells 1", "Tumor cells 2", "Tumor cells 3"])
    )[0]

    inf_genes = genes(INFERENCE_LIST)
    score_genes = genes(SCORE_LIST)
    src_inf = build_mapping(source_symbols, inf_genes)
    src_score = build_mapping(source_symbols, score_genes)
    inf_counts = rows_to_csr(x, eligible, src_inf, len(inf_genes))
    score_counts = rows_to_csr(x, eligible, src_score, len(score_genes))

    sparse.save_npz(PRED_DIR / "GSE242299_TUMOR_INFERENCE_COUNTS.npz", inf_counts, compressed=True)
    sparse.save_npz(SCORE_DIR / "GSE242299_TUMOR_SCORE_COUNTS_SEALED.npz", score_counts, compressed=True)
    (PRED_DIR / "INFERENCE_GENES.txt").write_text("\n".join(inf_genes) + "\n", encoding="utf-8")
    (SCORE_DIR / "SCORE_GENES.txt").write_text("\n".join(score_genes) + "\n", encoding="utf-8")

    # Raw barcode lookup from the 147,456-column author library convention.
    barcode_cache = {}
    for lib in sorted(set(library[eligible])):
        paths = list((ROOT / "raw_mtx").glob(f"*_{lib}_barcodes.tsv.gz"))
        if len(paths) == 1 and paths[0].stat().st_size > 0:
            import gzip
            with gzip.open(paths[0], "rt") as g:
                barcode_cache[lib] = [line.rstrip("\r\n") for line in g]

    meta_rows = []
    for pos, r in enumerate(eligible):
        local = int(global_index[r] % 147456)
        bc = barcode_cache.get(library[r], [])
        barcode = bc[local] if local < len(bc) else "NA"
        meta_rows.append({
            "external_row": pos,
            "h5ad_row": int(r),
            "patient_id": patient[r],
            "sample_id": sample[r],
            "library_name": library[r],
            "global_raw_index": int(global_index[r]),
            "local_raw_index": local,
            "barcode": barcode,
            "compound_key": f"{library[r]}::{barcode}",
            "tissue": tissue[r],
            "broad_cell_type": broad[r],
            "cell_type": cell_type[r],
            "inference_depth": int(inf_counts[pos].sum()),
        })
    with (PRED_DIR / "GSE242299_TUMOR_CELL_METADATA.csv").open("w", newline="", encoding="utf-8-sig") as out:
        w = csv.DictWriter(out, fieldnames=list(meta_rows[0]))
        w.writeheader(); w.writerows(meta_rows)

integrity["eligible_tumor_cells"] = len(meta_rows)
integrity["eligible_compound_keys_unique"] = len({r["compound_key"] for r in meta_rows}) == len(meta_rows)
integrity["inference_shape"] = list(inf_counts.shape)
integrity["score_shape"] = list(score_counts.shape)
integrity["inference_dtype"] = str(inf_counts.dtype)
integrity["score_dtype"] = str(score_counts.dtype)
integrity["inference_nnz"] = int(inf_counts.nnz)
integrity["score_nnz"] = int(score_counts.nnz)
integrity["inference_zero_depth_cells"] = int(np.sum(np.asarray(inf_counts.sum(axis=1)).ravel() == 0))
integrity["score_zero_depth_cells"] = int(np.sum(np.asarray(score_counts.sum(axis=1)).ravel() == 0))
(AUDIT / "h5ad_counts_integrity.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")

patient_rows = []
for p in [f"P{i}" for i in range(2, 10)]:
    ix = np.asarray([i for i, r in enumerate(meta_rows) if r["patient_id"] == p], dtype=int)
    selected_h5_rows = eligible[ix]
    total = row_sums[selected_h5_rows].astype(float)
    idepth = np.asarray(inf_counts[ix].sum(axis=1)).ravel().astype(float)
    sdepth = np.asarray(score_counts[ix].sum(axis=1)).ravel().astype(float)
    inf_sub = inf_counts[ix]
    score_sub = score_counts[ix]
    patient_rows.append({
        "patient_id": p,
        "tumor_cells": int(len(ix)),
        "total_umi_min": int(np.min(total)),
        "total_umi_q1": float(np.quantile(total, .25)),
        "total_umi_median": float(np.median(total)),
        "total_umi_mean": float(np.mean(total)),
        "total_umi_q3": float(np.quantile(total, .75)),
        "total_umi_max": int(np.max(total)),
        "inference_depth_median": float(np.median(idepth)),
        "score_depth_median_sealed": float(np.median(sdepth)),
        "inference_genes_detected": int(np.sum(np.asarray(inf_sub.sum(axis=0)).ravel() > 0)),
        "score_genes_detected_sealed": int(np.sum(np.asarray(score_sub.sum(axis=0)).ravel() > 0)),
        "libraries": "|".join(sorted({meta_rows[i]["library_name"] for i in ix})),
    })
with (AUDIT / "h5ad_tumor_patient_summary.csv").open("w", newline="", encoding="utf-8-sig") as out:
    w = csv.DictWriter(out, fieldnames=list(patient_rows[0]))
    w.writeheader(); w.writerows(patient_rows)

with np.load(CHECKPOINT, allow_pickle=False) as z:
    checkpoint = {k: list(z[k].shape) for k in z.files}
compatibility = {
    "checkpoint_path": str(CHECKPOINT),
    "checkpoint_sha256": sha256(CHECKPOINT),
    "checkpoint_arrays": checkpoint,
    "inference_gene_count": len(inf_genes),
    "score_gene_count": len(score_genes),
    "inference_gene_sha256": sha256(INFERENCE_LIST),
    "score_gene_sha256": sha256(SCORE_LIST),
    "predictor_input_path": str(PRED_DIR / "GSE242299_TUMOR_INFERENCE_COUNTS.npz"),
    "predictor_input_sha256": sha256(PRED_DIR / "GSE242299_TUMOR_INFERENCE_COUNTS.npz"),
    "score_input_path": str(SCORE_DIR / "GSE242299_TUMOR_SCORE_COUNTS_SEALED.npz"),
    "score_input_sha256": sha256(SCORE_DIR / "GSE242299_TUMOR_SCORE_COUNTS_SEALED.npz"),
    "prediction_executed": False,
    "scoring_executed": False,
}
(AUDIT / "frozen_model_compatibility.json").write_text(json.dumps(compatibility, indent=2), encoding="utf-8")
print(json.dumps({"integrity": integrity, "patient_rows": patient_rows, "compatibility": compatibility}, indent=2))
