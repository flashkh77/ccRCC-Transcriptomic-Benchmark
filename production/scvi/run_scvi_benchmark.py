from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import anndata as ad
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import scvi
import torch

from framework import (
    FOLDS, array_hash, assert_isolation, b0_rate, estimate_theta_mom,
    newton_fit, normalize_inference, predict, sha256_file,
    standardize_apply, standardize_train, unit_tests, write_csv, write_json,
)

RUN = Path(os.environ["CCRCC_RUN_ROOT"])
SOURCE = Path(os.environ["CCRCC_BENCHMARK_SOURCE"])
CONFIG = json.loads((RUN / "config/SCVI128_CONFIG_FREEZE.json").read_text(encoding="utf-8"))


def train_scvi_fold(y_train, y_validation, fold, seed):
    scvi.settings.seed = int(seed)
    torch.manual_seed(int(seed))
    torch.set_num_threads(8)
    train = ad.AnnData(X=y_train.copy())
    train.var_names = [f"I{i:05d}" for i in range(y_train.shape[1])]
    train.obs_names = [f"TR{i:06d}" for i in range(y_train.shape[0])]
    scvi.model.SCVI.setup_anndata(train)
    model = scvi.model.SCVI(
        train,
        n_latent=CONFIG["n_latent"],
        n_hidden=CONFIG["n_hidden"],
        n_layers=CONFIG["n_layers"],
        dropout_rate=CONFIG["dropout_rate"],
        dispersion=CONFIG["dispersion"],
        gene_likelihood=CONFIG["gene_likelihood"],
        latent_distribution=CONFIG["latent_distribution"],
        use_observed_lib_size=CONFIG["use_observed_lib_size"],
    )
    t0 = time.time()
    model.train(
        max_epochs=CONFIG["max_epochs"],
        batch_size=CONFIG["batch_size"],
        early_stopping=CONFIG["early_stopping"],
        accelerator="cpu",
        devices=1,
        check_val_every_n_epoch=None,
        enable_checkpointing=False,
        plan_kwargs={
            "lr": CONFIG["learning_rate"],
            "weight_decay": CONFIG["weight_decay"],
        },
        deterministic=True,
        gradient_clip_val=CONFIG["gradient_clip_val"],
        enable_progress_bar=False,
        logger=False,
    )
    elapsed = time.time() - t0
    z_train = model.get_latent_representation(adata=train, give_mean=True)
    validation = ad.AnnData(X=y_validation.copy())
    validation.var_names = train.var_names.copy()
    validation.obs_names = [f"VA{i:06d}" for i in range(y_validation.shape[0])]
    z_validation = model.get_latent_representation(adata=validation, give_mean=True)
    history = model.history
    if history:
        elbo_key = "elbo_train" if "elbo_train" in history else next(iter(history.keys()))
        elbo = np.asarray(history[elbo_key]).ravel()
        initial_metric = float(elbo[0])
        final_metric = float(elbo[-1])
        metric_status = "AVAILABLE"
    else:
        elbo = np.asarray([], dtype=float)
        initial_metric = "NOT_AVAILABLE_LOGGER_DISABLED"
        final_metric = "NOT_AVAILABLE_LOGGER_DISABLED"
        metric_status = "NOT_AVAILABLE_LOGGER_DISABLED"
    return model, np.asarray(z_train), np.asarray(z_validation), {
        "fold_id": fold,
        "seed": int(seed),
        "epochs_requested": int(CONFIG["max_epochs"]),
        "epochs_recorded": int(elbo.size),
        "initial_training_metric": initial_metric,
        "final_training_metric": final_metric,
        "training_metric_status": metric_status,
        "finite_latent_train": bool(np.isfinite(z_train).all()),
        "finite_latent_validation": bool(np.isfinite(z_validation).all()),
        "elapsed_seconds": elapsed,
    }


def main():
    started = time.time()
    tests = unit_tests()
    write_csv(RUN / "tests/NONFIT_REGRESSION_TESTS.csv", tests)
    if not all(x["status"] == "PASS" for x in tests):
        raise RuntimeError("NONFIT_GATE_FAILED")
    yI = sp.load_npz(SOURCE / "features/shared/INFERENCE_COUNTS_7373x11050.npz").tocsr()
    meta = np.load(SOURCE / "features/shared/CELL_METADATA.npz", allow_pickle=False)
    patients = meta["patients"].astype(str)
    keys = meta["keys"].astype(str)
    inference_genes = (SOURCE / "features/shared/INFERENCE_GENES.txt").read_text(encoding="utf-8").splitlines()
    if len(inference_genes) != 11050:
        raise RuntimeError("INFERENCE_GENE_COUNT_MISMATCH")
    _, depth = normalize_inference(yI)
    training_rows = []
    decoder_rows = []
    trace_rows = []
    lock_rows = []
    isolation_rows = []
    for fold, val_patients in FOLDS.items():
        idx = np.load(SOURCE / f"features/shared/{fold}_INDEX.npz")
        tr = idx["train_indices"]
        va = idx["validation_indices"]
        iso = assert_isolation(patients, tr, va, inference_genes, None)
        iso.update({"fold_id": fold, "train_cells": int(tr.size), "validation_cells": int(va.size), "status": "PASS"})
        isolation_rows.append(iso)
        ytr = sp.load_npz(SOURCE / f"features/shared/{fold}_TRAIN_SCORE_COUNTS.npz").tocsr()
        rate0 = b0_rate(ytr, depth[tr])
        theta, theta_status, nobs = estimate_theta_mom(ytr, depth[tr], rate0)
        if theta_status != "PASS":
            raise RuntimeError(f"THETA_GATE:{fold}:{theta_status}")
        model, raw_tr, raw_va, training = train_scvi_fold(yI[tr], yI[va], fold, CONFIG["fold_seeds"][fold])
        if raw_tr.shape != (tr.size, 128) or raw_va.shape != (va.size, 128):
            raise RuntimeError(f"LATENT_SHAPE:{fold}:{raw_tr.shape}:{raw_va.shape}")
        xtr, mean, sd = standardize_train(raw_tr)
        xva = standardize_apply(raw_va, mean, sd)
        mu0tr = depth[tr, None] * rate0[None, :]
        mu0va = depth[va, None] * rate0[None, :]
        beta, trace, summary = newton_fit(xtr, ytr, mu0tr, theta, fold, "SCVI128")
        trace_rows.extend(trace)
        decoder_rows.append(summary)
        mu_scvi = predict(mu0va, xva, beta).astype(np.float32)
        mu_b0 = mu0va.astype(np.float32)
        model_path = RUN / f"checkpoints/{fold}_SCVI_MODEL"
        model.save(model_path, overwrite=False, save_anndata=False)
        ckpt_path = RUN / f"checkpoints/{fold}_SCVI128_DECODER.npz"
        np.savez_compressed(ckpt_path, beta=beta, theta=theta, rate0=rate0, feature_mean=mean, feature_sd=sd)
        pred_path = RUN / f"predictions/{fold}_SCVI128_LOCKED.npz"
        np.savez_compressed(pred_path, cell_keys=keys[va], patients=patients[va], theta=np.asarray(theta), B0=mu_b0, SCVI128=mu_scvi)
        lock_rows.append({"fold_id": fold, "path": str(pred_path), "sha256": sha256_file(pred_path), "canonical_content_sha256": array_hash(mu_b0, mu_scvi), "cells": int(va.size), "locked_before_scoring": True, "validation_score_accessed_by_predictor": False})
        training.update({"theta": theta, "theta_status": theta_status, "theta_observations": nobs, "latent_train_hash": array_hash(raw_tr), "latent_validation_hash": array_hash(raw_va), "model_dir": str(model_path), "decoder_checkpoint_sha256": sha256_file(ckpt_path)})
        training_rows.append(training)
        write_json(RUN / f"logs/{fold}_PREDICTOR_COMPLETE.json", {"status": "PASS", "prediction_sha256": lock_rows[-1]["sha256"], "sealed_score_accessed": False})
    write_csv(RUN / "results/01_ISOLATION_AUDIT.csv", isolation_rows)
    write_csv(RUN / "results/02_SCVI_TRAINING.csv", training_rows)
    write_csv(RUN / "results/03_DECODER_CONVERGENCE.csv", decoder_rows)
    write_csv(RUN / "results/04_DECODER_TRACE.csv", trace_rows)
    write_csv(RUN / "results/05_PREDICTION_LOCK_MANIFEST.csv", lock_rows)
    write_json(RUN / "logs/PREDICTOR_STATUS.json", {"status": "PASS", "elapsed_seconds": time.time() - started, "python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__, "scvi": scvi.__version__, "torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "sealed_patients_accessed": False, "validation_score_accessed": False})


if __name__ == "__main__":
    main()
