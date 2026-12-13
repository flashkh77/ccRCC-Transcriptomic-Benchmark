from __future__ import annotations

import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from framework import FOLDS, patient_metrics, sha256_file, write_csv, write_json

RUN = Path(os.environ["CCRCC_RUN_ROOT"])
SOURCE = Path(os.environ["CCRCC_BENCHMARK_SOURCE"])


def exact_signflip_p(values):
    values = np.asarray(values, float)
    observed = abs(values.mean())
    means = []
    for signs in itertools.product((-1.0, 1.0), repeat=values.size):
        means.append(abs(np.mean(values * np.asarray(signs))))
    return float(np.mean(np.asarray(means) >= observed - 1e-15))


def bootstrap_ci(values, seed=20262799, n=20000):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    sims = np.mean(values[rng.integers(0, values.size, size=(n, values.size))], axis=1)
    return float(np.quantile(sims, 0.025)), float(np.quantile(sims, 0.975))


def main():
    locks = pd.read_csv(RUN / "results/05_PREDICTION_LOCK_MANIFEST.csv")
    if len(locks) != 4 or not locks.locked_before_scoring.all():
        raise RuntimeError("PREDICTION_LOCK_GATE")
    patient_rows = []
    score_access = []
    inference_genes = (SOURCE / "features/shared/INFERENCE_GENES.txt").read_text(encoding="utf-8").splitlines()
    score_genes = (SOURCE / "sealed_scoring/SCORE_GENES.txt").read_text(encoding="utf-8").splitlines()
    gene_overlap = sorted(set(map(str.upper, inference_genes)) & set(map(str.upper, score_genes)))
    if len(inference_genes) != 11050 or len(score_genes) != 2734 or gene_overlap:
        raise RuntimeError("GENE_ISOLATION_GATE")
    for fold in FOLDS:
        new_path = RUN / f"predictions/{fold}_SCVI128_LOCKED.npz"
        expected = locks.loc[locks.fold_id == fold, "sha256"].iloc[0]
        if sha256_file(new_path) != expected:
            raise RuntimeError(f"NEW_PREDICTION_HASH:{fold}")
        old_path = SOURCE / f"predictions/{fold}_LOCKED_PREDICTIONS.npz"
        new = np.load(new_path, allow_pickle=False)
        old = np.load(old_path, allow_pickle=False)
        if not np.array_equal(new["cell_keys"], old["cell_keys"]) or not np.array_equal(new["patients"], old["patients"]):
            raise RuntimeError(f"PREDICTION_KEY_MISMATCH:{fold}")
        y_path = SOURCE / f"sealed_scoring/{fold}_VALIDATION_SCORE_COUNTS.npz"
        meta_path = SOURCE / f"sealed_scoring/{fold}_VALIDATION_METADATA.npz"
        y = sp.load_npz(y_path).tocsr()
        smeta = np.load(meta_path, allow_pickle=False)
        if not np.array_equal(new["cell_keys"], smeta["keys"].astype(str)):
            raise RuntimeError(f"SCORE_KEY_MISMATCH:{fold}")
        checkpoint = np.load(SOURCE / f"checkpoints/{fold}_SVD128.npz", allow_pickle=False)
        rate0 = checkpoint["rate0"]
        theta = float(new["theta"])
        for patient in sorted(set(new["patients"].astype(str))):
            ix = np.where(new["patients"].astype(str) == patient)[0]
            y_patient = y[ix]
            for model, mu in [("B0", new["B0"]), ("SCVI128", new["SCVI128"]), ("SVD128", old["SVD128"])]:
                met = patient_metrics(y_patient, mu[ix], theta, rate0)
                patient_rows.append({"fold_id": fold, "patient_id": patient, "model": model, "n_cells": int(ix.size), "theta": theta, **met})
        score_access.append({"fold_id": fold, "score_counts_path": str(y_path), "score_counts_sha256": sha256_file(y_path), "accessed_after_prediction_lock": True, "status": "PASS"})
    df = pd.DataFrame(patient_rows)
    base = df[df.model == "B0"].set_index("patient_id")["NLL"]
    df["B0_NLL"] = df.patient_id.map(base)
    df["Delta_B0"] = df["B0_NLL"] - df["NLL"]
    df["relative_nll_improvement"] = df["Delta_B0"] / df["B0_NLL"].abs().clip(lower=1e-300)
    write_csv(RUN / "results/06_PATIENT_LEVEL_COMPARISON.csv", df.to_dict("records"))
    wide = df.pivot(index="patient_id", columns="model", values="Delta_B0")
    diff = (wide.SCVI128 - wide.SVD128).sort_index()
    lo, hi = bootstrap_ci(diff.values)
    practical = 0.0025
    summary = [{
        "contrast": "SCVI128_MINUS_SVD128",
        "n_patients": int(diff.size),
        "mean_paired_difference": float(diff.mean()),
        "median_paired_difference": float(diff.median()),
        "bootstrap95_low": lo,
        "bootstrap95_high": hi,
        "exact_signflip_p": exact_signflip_p(diff.values),
        "patients_scvi_better": int((diff > 0).sum()),
        "practical_effect_threshold": practical,
        "practical_effect_status": "PASS" if diff.mean() >= practical else "FAIL",
        "strict_replacement_status": "PASS" if diff.mean() >= practical and lo > 0 and (diff > 0).sum() >= 8 else "FAIL",
    }]
    write_csv(RUN / "results/07_PAIRED_STATISTICAL_COMPARISON.csv", summary)
    write_csv(RUN / "audit/SCORE_ACCESS_AUDIT.csv", score_access)
    write_csv(RUN / "audit/GENE_ISOLATION_AUDIT.csv", [{"inference_genes": len(inference_genes), "score_genes": len(score_genes), "overlap": len(gene_overlap), "status": "PASS"}])
    write_json(RUN / "logs/SCORER_STATUS.json", {"status": "PASS", "prediction_hash_verified_before_score": True, "patients_scored": int(diff.size), "models": ["B0", "SVD128", "SCVI128"]})


if __name__ == "__main__":
    main()
