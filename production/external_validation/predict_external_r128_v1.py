from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


RUN = Path(__file__).resolve().parents[1]
AUDIT = Path(os.environ["PAPER1_EXTERNAL_INPUT_ROOT"])
REFERENCE = Path(os.environ["PAPER1_R128_REFERENCE"])
PREDICTOR_DIR = AUDIT / "external_input" / "predictor_input"
COUNTS = PREDICTOR_DIR / "GSE242299_TUMOR_INFERENCE_COUNTS.npz"
META = PREDICTOR_DIR / "GSE242299_TUMOR_CELL_METADATA.csv"
GENES = PREDICTOR_DIR / "INFERENCE_GENES.txt"
CANONICAL_GENES = Path(os.environ["PAPER1_INFERENCE_GENES"])

EXPECTED = {
    str(REFERENCE): "AF62EB62CD0635B1029458A856B2AC5988E19066C24C05BE40D3C6A12FE48A07",
    str(COUNTS): "98CE60610B89BD2ABB34AA8D425E40036C8A9C8CDDCE956723726192EF1F01AE",
    str(GENES): "89BE55652F6A7C7D80A8FC8247F63556CAF8D8DF0E6FA1B0158EF77F9A76F09C",
    str(CANONICAL_GENES): "9428A89FD26568EBB49D2063654E87FE6ED63E1D73678A577D9ABDE1028A1EAB",
}
EXPECTED_PATIENT_COUNTS = {"P2": 1313, "P3": 57, "P4": 223, "P5": 401, "P6": 89, "P7": 357, "P8": 128, "P9": 440}
FORBIDDEN_METADATA_TOKENS = ("score", "total_umi", "target", "observed_score")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def sparse_content_hash(x: sp.csr_matrix) -> str:
    h = hashlib.sha256()
    for a in (x.data, x.indices, x.indptr, np.asarray(x.shape, dtype=np.int64)):
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
        h.update(a.tobytes())
    return h.hexdigest().upper()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    started = time.time()
    accessed = []
    for raw, expected in EXPECTED.items():
        path = Path(raw)
        actual = sha256(path)
        accessed.append({"path": str(path), "role": "predictor_allowed", "sha256": actual})
        if actual != expected:
            raise RuntimeError(f"FROZEN_HASH_MISMATCH:{path}")

    genes = [x.strip() for x in GENES.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    canonical_genes = [x.strip() for x in CANONICAL_GENES.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    if len(genes) != 11050 or len(set(genes)) != 11050:
        raise RuntimeError("INFERENCE_GENE_CONTRACT_FAILURE")
    if genes != canonical_genes:
        raise RuntimeError("INFERENCE_GENE_CONTENT_OR_ORDER_MISMATCH")

    y = sp.load_npz(COUNTS).tocsr()
    if y.shape != (3008, 11050) or y.dtype != np.int32 or y.nnz != 1329893:
        raise RuntimeError("INFERENCE_COUNTS_SHAPE_OR_DTYPE_FAILURE")
    if y.data.size == 0 or np.any(y.data < 0):
        raise RuntimeError("INFERENCE_COUNTS_INVALID")

    meta = pd.read_csv(META, encoding="utf-8-sig")
    accessed.append({"path": str(META), "role": "predictor_allowed", "sha256": sha256(META)})
    forbidden = [c for c in meta.columns if any(t in c.lower() for t in FORBIDDEN_METADATA_TOKENS)]
    if forbidden:
        raise RuntimeError(f"FORBIDDEN_PREDICTOR_METADATA:{forbidden}")
    if len(meta) != 3008 or not {"patient_id", "compound_key"}.issubset(meta.columns):
        raise RuntimeError("PREDICTOR_METADATA_CONTRACT_FAILURE")
    patient_counts = meta["patient_id"].astype(str).value_counts().sort_index().to_dict()
    if patient_counts != EXPECTED_PATIENT_COUNTS:
        raise RuntimeError(f"PATIENT_CELL_COUNT_MISMATCH:{patient_counts}")
    if meta["compound_key"].astype(str).duplicated().any():
        raise RuntimeError("DUPLICATE_COMPOUND_CELL_KEY")

    depth = np.asarray(y.sum(axis=1)).ravel().astype(np.float64)
    if np.any(depth <= 0):
        raise RuntimeError("ZERO_INFERENCE_LIBRARY")
    x = y.astype(np.float64).multiply((10000.0 / depth)[:, None]).tocsr()
    x.data = np.log1p(x.data)

    with np.load(REFERENCE, allow_pickle=False) as ref:
        required = {"beta", "svd_components", "feature_mean", "feature_sd", "rate0", "theta"}
        if not required.issubset(ref.files):
            raise RuntimeError("REFERENCE_ARRAY_MISSING")
        beta = np.asarray(ref["beta"], np.float64)
        components = np.asarray(ref["svd_components"], np.float64)
        mean = np.asarray(ref["feature_mean"], np.float64)
        sd = np.asarray(ref["feature_sd"], np.float64)
        rate0 = np.asarray(ref["rate0"], np.float64)
        theta = float(ref["theta"])
    if beta.shape != (128, 2734) or components.shape != (128, 11050) or mean.shape != (128,) or sd.shape != (128,) or rate0.shape != (2734,):
        raise RuntimeError("REFERENCE_DIMENSION_MISMATCH")
    if np.any(sd <= 0) or np.any(rate0 <= 0) or not np.isfinite(theta):
        raise RuntimeError("REFERENCE_NUMERIC_INVALID")

    raw = np.asarray(x @ components.T, dtype=np.float64)
    features = (raw - mean) / sd
    eta = features @ beta
    if not np.all(np.isfinite(eta)) or np.max(np.abs(eta)) > 30.0:
        raise RuntimeError("INVALID_RESIDUAL_ETA")
    mu_b0 = depth[:, None] * rate0[None, :]
    mu_r128 = mu_b0 * np.exp(eta)
    if not np.all(np.isfinite(mu_b0)) or not np.all(np.isfinite(mu_r128)) or np.any(mu_b0 <= 0) or np.any(mu_r128 <= 0):
        raise RuntimeError("INVALID_EXTERNAL_PREDICTION")

    pred_path = RUN / "predictions" / "GSE242299_R128_LOCKED_PREDICTIONS.npz"
    np.savez_compressed(
        pred_path,
        compound_cell_key=meta["compound_key"].astype(str).to_numpy(dtype="U"),
        patient_id=meta["patient_id"].astype(str).to_numpy(dtype="U"),
        inference_exposure=depth,
        B0=np.asarray(mu_b0, dtype=np.float32),
        R128_NEWTON=np.asarray(mu_r128, dtype=np.float32),
        theta=np.asarray(theta, dtype=np.float64),
    )
    prediction_sha = sha256(pred_path)
    lock = {
        "status": "PREDICTION_LOCKED",
        "created_local_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "prediction_path": str(pred_path),
        "prediction_bytes": pred_path.stat().st_size,
        "prediction_sha256": prediction_sha,
        "reference_checkpoint_sha256": EXPECTED[str(REFERENCE)],
        "inference_counts_file_sha256": EXPECTED[str(COUNTS)],
        "inference_counts_content_sha256": sparse_content_hash(y),
        "external_inference_gene_file_sha256": EXPECTED[str(GENES)],
        "canonical_inference_gene_file_sha256": EXPECTED[str(CANONICAL_GENES)],
        "gene_content_and_order_match": True,
        "patients": sorted(EXPECTED_PATIENT_COUNTS),
        "patient_cell_counts": patient_counts,
        "cells": 3008,
        "inference_genes": 11050,
        "score_genes_loaded": False,
        "sealed_score_directory_accessed": False,
        "predictor_allowed_files": accessed,
        "prediction_shape": [3008, 2734],
        "b0_min": float(mu_b0.min()),
        "b0_max": float(mu_b0.max()),
        "r128_min": float(mu_r128.min()),
        "r128_max": float(mu_r128.max()),
        "theta": theta,
        "elapsed_seconds": time.time() - started,
    }
    write_json(RUN / "predictions" / "PREDICTION_LOCK.json", lock)
    write_json(RUN / "logs" / "PREDICTOR_ACCESS_AUDIT.json", {
        "process": "predictor_only",
        "allowed_scope": "INFERENCE_GENES_ONLY",
        "files_accessed": accessed,
        "score_counts_accessed": False,
        "score_gene_list_accessed": False,
        "prediction_sha256": prediction_sha,
    })
    print(json.dumps({"status": "PREDICTION_LOCKED", "prediction_sha256": prediction_sha, "elapsed_seconds": lock["elapsed_seconds"]}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write_json(RUN / "logs" / "PREDICTOR_FAILURE.json", {"status": "FAILED_BEFORE_SCORING", "error": repr(exc)})
        raise
