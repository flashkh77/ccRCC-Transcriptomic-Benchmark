from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper1_bib.isolation import FoldSplit, GenePartition, validate_gene_isolation, validate_patient_isolation
from paper1_bib.nb2_decoder import DecoderContract, nb2_loss_grad, predict_from_offset
from paper1_bib.representation import FrozenLinearRepresentation, RepresentationAudit
from paper1_bib.calibration import calibration_summary


def run():
    tests = []
    tests.append(validate_patient_isolation(np.array(["A", "B"]), FoldSplit(("A",), ("B",)))["status"] == "PASS")
    tests.append(validate_gene_isolation(GenePartition(("I1",), ("S1",)))["status"] == "PASS")
    rep = FrozenLinearRepresentation(np.zeros(2), np.ones(2), np.eye(2), ("A",))
    tests.append(np.array_equal(rep.transform(np.eye(2)), np.eye(2)))
    tests.append(RepresentationAudit("SVD128", 128, ("A",), False, True).validate()["status"] == "PASS")
    mu0 = np.array([[1.0, 2.0], [0.5, 1.5]])
    x = np.array([[0.2, -0.1], [0.0, 0.3]])
    beta = np.zeros((2, 2))
    tests.append(np.array_equal(predict_from_offset(mu0, x, beta), mu0))
    y = np.array([[1.0, 1.0], [0.0, 2.0]])
    loss, grad = nb2_loss_grad(beta, x, y, mu0, 2.0)
    tests.append(np.isfinite(loss) and np.all(np.isfinite(grad)))
    eps = 1e-6
    bp, bm = beta.copy(), beta.copy(); bp[0, 0] += eps; bm[0, 0] -= eps
    numerical = (nb2_loss_grad(bp, x, y, mu0, 2.0)[0] - nb2_loss_grad(bm, x, y, mu0, 2.0)[0]) / (2 * eps)
    tests.append(abs(numerical - grad[0, 0]) < 1e-6)
    tests.append(calibration_summary(y, mu0)["P_over_O"] > 0)
    contract = DecoderContract()
    tests.append(contract.max_outer_iterations == 120 and contract.ridge_lambda == 1.0)
    if not all(tests):
        raise SystemExit(f"FAIL:{tests}")
    print(f"PASS {sum(tests)}/{len(tests)}")


if __name__ == "__main__":
    run()
