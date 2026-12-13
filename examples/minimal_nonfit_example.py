from __future__ import annotations

import numpy as np

from paper1_bib.nb2_decoder import predict_from_offset


mu_b0 = np.array([[1.0, 2.0], [0.5, 1.5]])
features = np.array([[0.2, -0.1], [0.0, 0.3]])
beta = np.zeros((2, 2))

# The frozen residual model must reduce exactly to B0 at beta == 0.
prediction = predict_from_offset(mu_b0, features, beta)
assert np.array_equal(prediction, mu_b0)
print("PASS: beta=0 exactly reproduces B0")
