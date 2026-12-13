"""Reusable, leakage-aware components for the Paper 1 prediction workflow."""

from .data_input import FrozenMatrixBundle, sha256_file
from .isolation import FoldSplit, GenePartition, validate_gene_isolation, validate_patient_isolation
from .nb2_decoder import DecoderContract, b0_rate, nb2_loss_grad, predict_from_offset
from .scoring import lock_prediction, verify_locked_prediction, score_patient
from .calibration import calibration_summary

__all__ = [
    "FrozenMatrixBundle", "sha256_file", "FoldSplit", "GenePartition",
    "validate_gene_isolation", "validate_patient_isolation", "DecoderContract",
    "b0_rate", "nb2_loss_grad", "predict_from_offset", "lock_prediction",
    "verify_locked_prediction", "score_patient", "calibration_summary",
]
