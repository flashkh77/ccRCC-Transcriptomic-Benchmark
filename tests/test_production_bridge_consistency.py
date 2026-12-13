from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from production_bridge import module_registry


def run():
    m = module_registry()
    prod = m["production_framework"]
    ref = m["nb2_decoder"]
    rows = []

    y = sp.csr_matrix(np.array([[1, 0, 2], [0, 1, 0]], dtype=np.int32))
    depth = np.array([10.0, 20.0])
    p_rate = prod.b0_rate(y, depth)
    r_rate = ref.b0_rate(y, depth, n_inference_genes=11050)
    rows.append(("b0_rate_exact", bool(np.array_equal(p_rate, r_rate))))

    x = np.array([[0.2, -0.1], [0.0, 0.3]])
    beta = np.zeros((2, 3))
    mu0 = depth[:, None] * p_rate[None, :]
    rows.append(("beta_zero_prediction_exact", bool(np.array_equal(prod.predict(mu0, x, beta), ref.predict_from_offset(mu0, x, beta)))))

    observed = y.toarray().astype(float)
    p_loss, p_grad, _, _ = prod.nb2_loss_grad(beta, x, observed, mu0, 2.0, True)
    r_loss, r_grad = ref.nb2_loss_grad(beta, x, observed, mu0, 2.0)
    rows.append(("nb2_objective_exact", bool(p_loss == r_loss)))
    rows.append(("nb2_gradient_exact", bool(np.array_equal(p_grad, r_grad))))

    metrics = prod.patient_metrics(y, mu0, 2.0, p_rate)
    score = m["independent_scoring"].score_patient(observed, mu0, 2.0)
    rows.append(("independent_nll_exact", bool(metrics["NLL"] == score["NLL"])))
    rows.append(("calibration_exact", bool(metrics["P_over_O"] == score["P_over_O"])))

    method = pd.read_csv(ROOT / "results" / "aggregate" / "METHOD_COMPARISON.csv")
    paired = pd.read_csv(ROOT / "results" / "aggregate" / "SCVI128_VS_SVD128_PAIRED.csv")
    scvi = method.loc[method.model.str.upper() == "SCVI128"].iloc[0]
    svd = method.loc[method.model.str.upper() == "SVD128"].iloc[0]
    rows.append(("historical_scvi_14_of_14", int(scvi.patients_improved_over_B0) == 14))
    rows.append(("historical_svd_14_of_14", int(svd.patients_improved_over_B0) == 14))
    rows.append(("historical_scvi_vs_svd_exact", abs(float(paired.mean_paired_difference.iloc[0]) - (-0.006441838449387164)) < 1e-15))
    rows.append(("historical_scvi_better_zero", int(paired.patients_scvi_better.iloc[0]) == 0))

    config = json.loads((ROOT / "configs" / "SCVI128_CONFIG_FREEZE.json").read_text(encoding="utf-8"))
    frozen = config["n_latent"] == 128 and config["max_epochs"] == 50 and config["ridge_lambda"] == 1.0 and config["decoder_max_outer_iterations"] == 120 and not config["hyperparameter_search"]
    rows.append(("scvi_contract_frozen", frozen))

    failed = [name for name, passed in rows if not passed]
    print(json.dumps({"tests": len(rows), "passed": len(rows) - len(failed), "failed": failed}, sort_keys=True))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
