from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
from scipy.special import gammaln


def _canonical_hash(array) -> str:
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(np.asarray(a.shape, np.int64).tobytes())
    h.update(a.tobytes())
    return h.hexdigest().upper()


def lock_prediction(path: str | Path, cell_ids, predicted_mean) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, cell_ids=np.asarray(cell_ids), predicted_mean=np.asarray(predicted_mean, np.float64))
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    return {"path": str(path), "sha256": file_hash, "content_sha256": _canonical_hash(predicted_mean), "locked": True}


def verify_locked_prediction(path: str | Path, expected_sha256: str):
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()
    if actual != expected_sha256.upper():
        raise RuntimeError("PREDICTION_HASH_MISMATCH")
    return actual


def _nb2_nll(y, mu, theta):
    return -(gammaln(y + theta) - gammaln(theta) - gammaln(y + 1) + theta * (np.log(theta) - np.log(theta + mu)) + y * (np.log(mu) - np.log(theta + mu)))


def score_patient(observed_score_counts, predicted_mean, theta) -> dict:
    y = np.asarray(observed_score_counts, np.float64)
    mu = np.asarray(predicted_mean, np.float64)
    if y.shape != mu.shape:
        raise ValueError("SCORE_SHAPE_MISMATCH")
    nll = _nb2_nll(y, mu, float(theta))
    observed = float(y.sum())
    predicted = float(mu.sum())
    return {"NLL": float(nll.mean()), "observed_total": observed, "predicted_total": predicted, "P_over_O": predicted / max(observed, 1e-300)}
