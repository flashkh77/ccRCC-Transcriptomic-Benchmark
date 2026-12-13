from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


@dataclass(frozen=True)
class FrozenMatrixBundle:
    counts: sp.csr_matrix
    cell_ids: np.ndarray
    patient_ids: np.ndarray
    gene_ids: np.ndarray

    def validate(self) -> dict:
        x = self.counts.tocsr()
        if x.shape != (len(self.cell_ids), len(self.gene_ids)):
            raise ValueError("MATRIX_METADATA_SHAPE_MISMATCH")
        if len(self.patient_ids) != x.shape[0]:
            raise ValueError("PATIENT_VECTOR_LENGTH_MISMATCH")
        if len(set(map(str, self.cell_ids))) != len(self.cell_ids):
            raise ValueError("DUPLICATE_CELL_ID")
        if len(set(map(str.upper, self.gene_ids))) != len(self.gene_ids):
            raise ValueError("DUPLICATE_GENE_ID")
        if x.data.size and (not np.all(np.isfinite(x.data)) or np.any(x.data < 0)):
            raise ValueError("INVALID_COUNTS")
        if x.data.size and not np.all(x.data == np.floor(x.data)):
            raise ValueError("NONINTEGER_COUNTS")
        return {"cells": x.shape[0], "genes": x.shape[1], "nnz": x.nnz, "status": "PASS"}


def load_npz_bundle(path: str | Path) -> FrozenMatrixBundle:
    """Load a compact exchange bundle without guessing matrix scale."""
    with np.load(Path(path), allow_pickle=False) as z:
        required = {"data", "indices", "indptr", "shape", "cell_ids", "patient_ids", "gene_ids"}
        missing = sorted(required.difference(z.files))
        if missing:
            raise KeyError(f"MISSING_FIELDS:{','.join(missing)}")
        counts = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        bundle = FrozenMatrixBundle(counts, z["cell_ids"], z["patient_ids"], z["gene_ids"])
    bundle.validate()
    return bundle
