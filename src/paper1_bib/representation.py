from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np


def _array_hash(*arrays) -> str:
    h = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(str(a.dtype).encode())
        h.update(np.asarray(a.shape, np.int64).tobytes())
        h.update(a.tobytes())
    return h.hexdigest().upper()


@dataclass(frozen=True)
class FrozenLinearRepresentation:
    """A frozen transform; it exposes no fit or adaptation method."""
    center: np.ndarray
    scale: np.ndarray
    components: np.ndarray
    training_patient_ids: tuple[str, ...]

    def __post_init__(self):
        if self.components.shape[1] != self.center.size or self.scale.size != self.center.size:
            raise ValueError("REPRESENTATION_DIMENSION_MISMATCH")
        if np.any(self.scale <= 0) or not np.all(np.isfinite(self.scale)):
            raise ValueError("INVALID_REPRESENTATION_SCALE")

    def transform(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.shape[1] != self.center.size:
            raise ValueError("INPUT_FEATURE_MISMATCH")
        z = ((x - self.center) / self.scale) @ self.components.T
        if not np.all(np.isfinite(z)):
            raise FloatingPointError("NONFINITE_REPRESENTATION")
        return z

    @property
    def content_hash(self) -> str:
        return _array_hash(self.center, self.scale, self.components)


@dataclass(frozen=True)
class RepresentationAudit:
    method: str
    latent_dim: int
    training_patients: tuple[str, ...]
    validation_adaptation: bool
    inference_genes_only: bool

    def validate(self) -> dict:
        if self.validation_adaptation:
            raise ValueError("VALIDATION_ADAPTATION_FORBIDDEN")
        if not self.inference_genes_only:
            raise ValueError("SCORE_GENE_ACCESS_FORBIDDEN")
        return {"method": self.method, "latent_dim": self.latent_dim, "status": "PASS"}
