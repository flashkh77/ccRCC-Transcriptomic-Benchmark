from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FoldSplit:
    train_patients: tuple[str, ...]
    validation_patients: tuple[str, ...]


@dataclass(frozen=True)
class GenePartition:
    inference_genes: tuple[str, ...]
    score_genes: tuple[str, ...]


def validate_patient_isolation(patient_ids, split: FoldSplit) -> dict:
    observed = set(map(str, np.asarray(patient_ids)))
    train, valid = set(split.train_patients), set(split.validation_patients)
    overlap = train & valid
    missing = (train | valid) - observed
    if overlap:
        raise ValueError(f"PATIENT_LEAKAGE:{sorted(overlap)}")
    if missing:
        raise ValueError(f"PATIENTS_NOT_FOUND:{sorted(missing)}")
    return {"train_patients": len(train), "validation_patients": len(valid), "overlap": 0, "status": "PASS"}


def validate_gene_isolation(partition: GenePartition) -> dict:
    inf = [g.upper() for g in partition.inference_genes]
    score = [g.upper() for g in partition.score_genes]
    if len(inf) != len(set(inf)) or len(score) != len(set(score)):
        raise ValueError("DUPLICATE_GENE_WITHIN_PARTITION")
    overlap = set(inf) & set(score)
    if overlap:
        raise ValueError(f"GENE_LEAKAGE:{sorted(overlap)[:5]}")
    return {"inference_genes": len(inf), "score_genes": len(score), "overlap": 0, "status": "PASS"}


def patient_masks(patient_ids, split: FoldSplit):
    patient_ids = np.asarray(patient_ids).astype(str)
    train = np.isin(patient_ids, split.train_patients)
    valid = np.isin(patient_ids, split.validation_patients)
    if np.any(train & valid):
        raise RuntimeError("PATIENT_MASK_OVERLAP")
    return train, valid
