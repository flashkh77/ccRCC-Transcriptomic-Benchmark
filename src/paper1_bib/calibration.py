from __future__ import annotations

import numpy as np


def calibration_summary(observed, predicted, baseline_rate=None) -> dict:
    y = np.asarray(observed, np.float64)
    mu = np.asarray(predicted, np.float64)
    if y.shape != mu.shape or np.any(mu <= 0):
        raise ValueError("INVALID_CALIBRATION_INPUT")
    ratio = float(mu.sum() / max(float(y.sum()), 1e-300))
    out = {"P_over_O": ratio, "abs_log_P_over_O": float(abs(np.log(max(ratio, 1e-300))))}
    if baseline_rate is not None:
        rate = np.asarray(baseline_rate, np.float64)
        if rate.ndim != 1 or rate.size != y.shape[1]:
            raise ValueError("BASELINE_RATE_DIMENSION_MISMATCH")
        q1, q2 = np.quantile(rate, [1 / 3, 2 / 3])
        for label, mask in (("low", rate <= q1), ("mid", (rate > q1) & (rate < q2)), ("high", rate >= q2)):
            out[f"{label}_observed"] = float(y[:, mask].sum())
            out[f"{label}_predicted"] = float(mu[:, mask].sum())
    return out
