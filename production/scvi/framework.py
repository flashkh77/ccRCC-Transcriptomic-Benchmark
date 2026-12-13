from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg

FOLDS = {
    "FOLD_1": ["GSE207493_RCC112", "GSE207493_RCC103", "GSE207493_RCC96"],
    "FOLD_2": ["GSE207493_RCC84", "GSE207493_RCC81", "GSE207493_RCC87"],
    "FOLD_3": ["GSE207493_RCC104", "GSE207493_RCC116", "GSE207493_RCC114", "GSE207493_RCC120"],
    "FOLD_4": ["GSE207493_RCC101", "GSE207493_RCC99", "GSE207493_RCC94", "GSE207493_RCC106"],
}

B0_ALPHA = 0.5
THETA_MIN = 0.01
THETA_MAX = 10000.0
THETA_MIN_OBS = 100
L2 = 1.0
MAX_OUTER = 120
CG_TOL = 1e-4
CG_MAXITER = 25
OBJ_TOL = 1e-7
PARAM_TOL = 2e-4
CONSECUTIVE = 5
ETA_LIMIT = 30.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def array_hash(*arrays) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(str(a.dtype).encode())
        h.update(np.asarray(a.shape, np.int64).tobytes())
        h.update(a.tobytes())
    return h.hexdigest().upper()


def sparse_hash(x: sp.spmatrix) -> str:
    x = x.tocsr()
    return array_hash(x.data, x.indices, x.indptr, np.asarray(x.shape, np.int64))


def write_csv(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def normalize_inference(y: sp.csr_matrix):
    depth = np.asarray(y.sum(axis=1)).ravel().astype(np.float64)
    if np.any(depth <= 0):
        raise RuntimeError("ZERO_INFERENCE_LIBRARY")
    x = y.multiply((10000.0 / depth)[:, None]).tocsr()
    x.data = np.log1p(x.data)
    return x, depth


def standardize_train(x):
    x = np.asarray(x, np.float64)
    mean = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-8] = 1.0
    return (x - mean) / sd, mean, sd


def standardize_apply(x, mean, sd):
    return (np.asarray(x, np.float64) - mean) / sd


def b0_rate(y_score_train: sp.csr_matrix, inference_total_train: np.ndarray):
    c = np.asarray(y_score_train.sum(axis=0)).ravel().astype(float)
    denom = float(np.sum(inference_total_train) + B0_ALPHA * 11050)
    rate = (c + B0_ALPHA) / denom
    if not np.all(np.isfinite(rate)) or np.any(rate <= 0):
        raise RuntimeError("INVALID_B0_RATE")
    return rate


def estimate_theta_mom(y: sp.csr_matrix, exposure, rate):
    n_obs = int(y.shape[0] * y.shape[1])
    if n_obs < THETA_MIN_OBS:
        return np.nan, "INSUFFICIENT_OBSERVATIONS", n_obs
    num = 0.0
    den = 0.0
    for start in range(0, y.shape[0], 256):
        stop = min(y.shape[0], start + 256)
        yy = y[start:stop].toarray().astype(float)
        mu = exposure[start:stop, None] * rate[None, :]
        num += float(np.sum(mu * mu))
        den += float(np.sum((yy - mu) ** 2 - yy))
    raw = THETA_MAX if den <= 0 else num / den
    theta = float(np.clip(raw, THETA_MIN, THETA_MAX))
    status = "PASS" if THETA_MIN < theta < THETA_MAX else "BOUNDARY_HIT"
    return theta, status, n_obs


def nb2_loss_grad(beta, x, y, mu0, theta, need_grad=True):
    eta = x @ beta
    if not np.all(np.isfinite(eta)) or np.max(np.abs(eta)) > ETA_LIMIT:
        return np.inf, None, None, None
    mu = mu0 * np.exp(eta)
    loss = float(np.sum((y + theta) * np.log(theta + mu) - y * np.log(mu)) + 0.5 * L2 * np.sum(beta * beta))
    if not need_grad:
        return loss, None, None, None
    g_eta = theta * (mu - y) / (theta + mu)
    h_eta = theta * mu * (theta + y) / ((theta + mu) ** 2)
    grad = x.T @ g_eta + L2 * beta
    hdiag = (x * x).T @ h_eta + L2
    return loss, grad, hdiag, h_eta


def _cg(A, rhs, M):
    counter = [0]
    callback = lambda _: counter.__setitem__(0, counter[0] + 1)
    try:
        sol, info = cg(A, rhs, rtol=CG_TOL, atol=0.0, maxiter=CG_MAXITER, M=M, callback=callback)
    except TypeError:
        sol, info = cg(A, rhs, tol=CG_TOL, atol=0.0, maxiter=CG_MAXITER, M=M, callback=callback)
    return sol, info, counter[0]


def newton_fit(x, y_sparse, mu0, theta, fold, model):
    y = y_sparse.toarray().astype(np.float64)
    beta = np.zeros((x.shape[1], y.shape[1]), np.float64)
    trace = []
    consecutive = 0
    status = "MAX_ITER"
    started = time.time()
    total_cg = 0
    for iteration in range(MAX_OUTER + 1):
        loss, grad, hdiag, h_eta = nb2_loss_grad(beta, x, y, mu0, theta, True)
        if not np.isfinite(loss) or grad is None or not np.all(np.isfinite(grad)):
            status = "NONFINITE_OBJECTIVE_OR_GRADIENT"
            break
        grad_l2 = float(np.linalg.norm(grad))
        grad_max = float(np.max(np.abs(grad)))
        if iteration == MAX_OUTER:
            trace.append({"fold_id": fold, "model": model, "iteration": iteration, "objective": loss, "gradient_l2": grad_l2, "gradient_max": grad_max, "relative_objective_change": np.nan, "max_beta_change": np.nan, "step": 0.0, "cg_iterations": 0, "backtracks": 0, "elapsed_seconds": time.time() - started})
            break
        shape = beta.shape
        def mv(flat):
            v = flat.reshape(shape)
            return (x.T @ (h_eta * (x @ v)) + L2 * v).ravel()
        def pmv(flat):
            return (flat.reshape(shape) / np.maximum(hdiag, 1e-12)).ravel()
        A = LinearOperator((beta.size, beta.size), matvec=mv, dtype=np.float64)
        M = LinearOperator((beta.size, beta.size), matvec=pmv, dtype=np.float64)
        direction_flat, info, n_cg = _cg(A, -grad.ravel(), M)
        total_cg += n_cg
        direction = direction_flat.reshape(shape)
        directional = float(np.sum(grad * direction))
        if not np.all(np.isfinite(direction)) or directional >= 0:
            status = "INVALID_NEWTON_DIRECTION"
            break
        step = 1.0
        accepted = False
        for backtracks in range(31):
            candidate = beta + step * direction
            candidate_loss = nb2_loss_grad(candidate, x, y, mu0, theta, False)[0]
            if np.isfinite(candidate_loss) and candidate_loss <= loss + 1e-4 * step * directional:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            status = "LINE_SEARCH_FAIL"
            break
        rel = float(abs(loss - candidate_loss) / max(abs(loss), 1.0))
        change = float(np.max(np.abs(candidate - beta)))
        trace.append({"fold_id": fold, "model": model, "iteration": iteration, "objective": loss, "candidate_objective": candidate_loss, "gradient_l2": grad_l2, "gradient_max": grad_max, "relative_objective_change": rel, "max_beta_change": change, "step": step, "cg_iterations": n_cg, "cg_info": int(info), "backtracks": backtracks, "elapsed_seconds": time.time() - started})
        beta = candidate
        consecutive = consecutive + 1 if rel < OBJ_TOL and change < PARAM_TOL else 0
        if consecutive >= CONSECUTIVE:
            status = "CONVERGED"
            break
    final_loss, final_grad, _, _ = nb2_loss_grad(beta, x, y, mu0, theta, True)
    summary = {"fold_id": fold, "model": model, "status": status, "iterations_completed": int(trace[-1]["iteration"] if trace else 0), "initial_objective": float(trace[0]["objective"] if trace else np.nan), "final_objective": float(final_loss), "final_gradient_l2": float(np.linalg.norm(final_grad)) if final_grad is not None else np.nan, "final_gradient_max": float(np.max(np.abs(final_grad))) if final_grad is not None else np.nan, "total_cg_iterations": total_cg, "elapsed_seconds": time.time() - started}
    return beta, trace, summary


def predict(mu0, x, beta):
    eta = x @ beta
    if not np.all(np.isfinite(eta)) or np.max(np.abs(eta)) > ETA_LIMIT:
        raise FloatingPointError("INVALID_PREDICTION_ETA")
    mu = mu0 * np.exp(eta)
    if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
        raise FloatingPointError("INVALID_PREDICTION_MU")
    return mu


def assert_isolation(patients, train_idx, validation_idx, inference_genes, score_genes=None):
    trp = set(patients[train_idx].astype(str))
    vap = set(patients[validation_idx].astype(str))
    if trp & vap:
        raise RuntimeError(f"PATIENT_LEAKAGE:{sorted(trp & vap)}")
    overlap = 0 if score_genes is None else len(set(map(str.upper, inference_genes)) & set(map(str.upper, score_genes)))
    if overlap:
        raise RuntimeError("GENE_SET_LEAKAGE")
    return {"train_patients": len(trp), "validation_patients": len(vap), "patient_overlap": 0, "gene_overlap": "DEFERRED_TO_SCORER" if score_genes is None else 0}


def nb2_nll(y, mu, theta):
    from scipy.special import gammaln
    return -(gammaln(y + theta) - gammaln(theta) - gammaln(y + 1) + theta * (np.log(theta) - np.log(theta + mu)) + y * (np.log(mu) - np.log(theta + mu)))


def patient_metrics(y_sparse, mu, theta, rate0):
    import math
    y = y_sparse.toarray().astype(float)
    mu = np.asarray(mu, float)
    nll = nb2_nll(y, mu, theta)
    observed = float(y.sum())
    predicted = float(mu.sum())
    q1, q2 = np.quantile(rate0, [1 / 3, 2 / 3])
    low = rate0 <= q1
    high = rate0 >= q2
    return {
        "NLL": float(nll.mean()),
        "predicted_total": predicted,
        "observed_total": observed,
        "P_over_O": predicted / max(observed, 1e-300),
        "abs_log_P_over_O": abs(math.log(max(predicted, 1e-300) / max(observed, 1e-300))),
        "zero_count_NLL": float(nll[y == 0].mean()),
        "low_B0_rate_NLL": float(nll[:, low].mean()),
        "high_B0_rate_NLL": float(nll[:, high].mean()),
    }


def unit_tests():
    rng = np.random.default_rng(20262700)
    x = rng.normal(size=(8, 4))
    y = rng.poisson(1.2, size=(8, 5)).astype(float)
    mu0 = rng.uniform(0.2, 2, size=(8, 5))
    beta = rng.normal(scale=0.02, size=(4, 5))
    theta = 2.0
    _, grad, _, _ = nb2_loss_grad(beta, x, y, mu0, theta, True)
    eps = 1e-6
    errs = []
    for r, c in [(0, 0), (2, 3), (3, 4)]:
        bp = beta.copy(); bm = beta.copy(); bp[r, c] += eps; bm[r, c] -= eps
        num = (nb2_loss_grad(bp, x, y, mu0, theta, False)[0] - nb2_loss_grad(bm, x, y, mu0, theta, False)[0]) / (2 * eps)
        errs.append(abs(num - grad[r, c]) / max(1, abs(num), abs(grad[r, c])))
    rows = [
        {"test": "nb2_gradient_fd", "value": max(errs), "threshold": 1e-5, "status": "PASS" if max(errs) < 1e-5 else "FAIL"},
        {"test": "beta_zero_b0", "value": 0, "threshold": 0, "status": "PASS" if np.array_equal(predict(mu0, x, np.zeros_like(beta)), mu0) else "FAIL"},
        {"test": "max_outer", "value": MAX_OUTER, "threshold": 120, "status": "PASS" if MAX_OUTER == 120 else "FAIL"},
        {"test": "ridge_lambda", "value": L2, "threshold": 1, "status": "PASS" if L2 == 1 else "FAIL"},
    ]
    return rows
