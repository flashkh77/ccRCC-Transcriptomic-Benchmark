from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class DecoderContract:
    b0_alpha: float = 0.5
    ridge_lambda: float = 1.0
    theta_min: float = 0.01
    theta_max: float = 10000.0
    max_outer_iterations: int = 120
    relative_objective_tolerance: float = 1e-7
    maximum_absolute_parameter_change: float = 2e-4
    consecutive_rounds: int = 5


def b0_rate(y_score_train: sp.spmatrix, inference_total_train, n_inference_genes: int, alpha: float = 0.5):
    counts = np.asarray(y_score_train.sum(axis=0)).ravel().astype(np.float64)
    denominator = float(np.sum(inference_total_train) + alpha * n_inference_genes)
    rate = (counts + alpha) / denominator
    if denominator <= 0 or np.any(rate <= 0) or not np.all(np.isfinite(rate)):
        raise ValueError("INVALID_B0_RATE")
    return rate


def nb2_loss_grad(beta, features, observed, offset_mean, theta, ridge_lambda=1.0):
    beta = np.asarray(beta, np.float64)
    x = np.asarray(features, np.float64)
    y = np.asarray(observed, np.float64)
    mu0 = np.asarray(offset_mean, np.float64)
    eta = x @ beta
    if np.max(np.abs(eta)) > 30 or not np.all(np.isfinite(eta)):
        return np.inf, None
    mu = mu0 * np.exp(eta)
    loss = float(np.sum((y + theta) * np.log(theta + mu) - y * np.log(mu)) + 0.5 * ridge_lambda * np.sum(beta * beta))
    gradient_eta = theta * (mu - y) / (theta + mu)
    gradient = x.T @ gradient_eta + ridge_lambda * beta
    return loss, gradient


def predict_from_offset(offset_mean, features, beta):
    eta = np.asarray(features, np.float64) @ np.asarray(beta, np.float64)
    mu = np.asarray(offset_mean, np.float64) * np.exp(eta)
    if np.any(mu <= 0) or not np.all(np.isfinite(mu)):
        raise FloatingPointError("INVALID_PREDICTED_MEAN")
    return mu
