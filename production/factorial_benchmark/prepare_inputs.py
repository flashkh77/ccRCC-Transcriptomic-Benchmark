from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

RUN = Path(os.environ.get("CCRCC_RUN_ROOT", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ["CCRCC_LOCAL_ROOT"])
ATLAS = Path(os.environ.get("CCRCC_ATLAS", ROOT / "Full_Atlas_Counts_Object_Reconstruction_V1/objects/GSE207493_FULL_ATLAS_FROZEN_COUNTS_102723.h5ad"))
TRANSFER_SAP = Path(os.environ.get("CCRCC_TRANSFER_SAP", ROOT / "Paper1_Transferable_State_SAP_V1"))
SOURCE_SCRIPT = Path(os.environ.get("CCRCC_SOURCE_SCRIPT", ROOT / "Paper1_Hypothesis_Driven_State_Evidence_V1/scripts/run_hypothesis_state_evidence.py"))
LOADER_DIR = Path(os.environ.get("CCRCC_LOADER_DIR", ROOT / "Paper1_K8_Smoke_Counts_Loader_Hotfix_V1/src"))
EXPECTED_ATLAS = "263EF7EAE9FE96C38BE4F13E3CB6CD963BF77F7C0ACA76B59F8EFACFD73F4D78"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def sparse_hash(x: sp.csr_matrix) -> str:
    x = x.copy().tocsr(); x.sum_duplicates(); x.sort_indices()
    h = hashlib.sha256()
    h.update(np.asarray(x.shape, np.int64).tobytes())
    h.update(str(x.dtype).encode())
    h.update(x.indptr.astype(np.int64).tobytes())
    h.update(x.indices.astype(np.int64).tobytes())
    h.update(x.data.tobytes())
    return h.hexdigest().upper()


def load_source():
    sys.path.insert(0, str(LOADER_DIR))
    if "resource" not in sys.modules:
        shim = types.ModuleType("resource")
        shim.RUSAGE_SELF = 0
        shim.getrusage = lambda *_: types.SimpleNamespace(ru_maxrss=0)
        sys.modules["resource"] = shim
    spec = importlib.util.spec_from_file_location("frozen_h2_source_local", SOURCE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.ATLAS = ATLAS
    module.SAP = TRANSFER_SAP
    module.LOADER_DIR = LOADER_DIR
    return module


def main():
    if sha256_file(ATLAS) != EXPECTED_ATLAS:
        raise RuntimeError("ATLAS_SHA256_MISMATCH")
    src = load_source()
    data = src.load_frozen_training_data()
    if set(data["patients"]) & set(src.HOLDOUT):
        raise RuntimeError("SEALED_PATIENT_ACCESS")
    if data["counts"].shape != (7373, 13784):
        raise RuntimeError("FROZEN_COUNT_SHAPE_MISMATCH")

    shared = RUN / "features/shared"
    sealed = RUN / "sealed_scoring"
    shared.mkdir(parents=True, exist_ok=True)
    sealed.mkdir(parents=True, exist_ok=True)
    sp.save_npz(shared / "INFERENCE_COUNTS_7373x11050.npz", data["yI"], compressed=True)
    np.savez_compressed(
        shared / "CELL_METADATA.npz",
        patients=np.asarray(data["patients"], dtype="U32"),
        keys=np.asarray(data["keys"], dtype="U128"),
        row_indices=np.asarray(data["row_indices"], dtype=np.int64),
    )
    (shared / "INFERENCE_GENES.txt").write_text("\n".join(data["inference_genes"]) + "\n", encoding="utf-8")
    (sealed / "SCORE_GENES.txt").write_text("\n".join(data["score_genes"]) + "\n", encoding="utf-8")

    rows = []
    for fold, val_patients in src.FOLDS.items():
        va = np.where(np.isin(data["patients"], val_patients))[0]
        tr = np.where(~np.isin(data["patients"], val_patients))[0]
        sp.save_npz(shared / f"{fold}_TRAIN_SCORE_COUNTS.npz", data["yS"][tr], compressed=True)
        np.savez_compressed(shared / f"{fold}_INDEX.npz", train_indices=tr, validation_indices=va)
        sp.save_npz(sealed / f"{fold}_VALIDATION_SCORE_COUNTS.npz", data["yS"][va], compressed=True)
        np.savez_compressed(sealed / f"{fold}_VALIDATION_METADATA.npz", patients=np.asarray(data["patients"][va], dtype="U32"), keys=np.asarray(data["keys"][va], dtype="U128"))
        rows.append({
            "fold_id": fold,
            "train_cells": int(tr.size),
            "validation_cells": int(va.size),
            "train_score_hash": sparse_hash(data["yS"][tr]),
            "validation_score_hash": sparse_hash(data["yS"][va]),
            "validation_patients": "|".join(val_patients),
        })

    pd.DataFrame(rows).to_csv(RUN / "inputs/FOLD_DATA_ISOLATION.csv", index=False, encoding="utf-8-sig")
    audit = {
        "status": "PASS",
        "atlas_sha256": data["atlas_hash"],
        "cells": 7373,
        "inference_genes": 11050,
        "score_genes": 2734,
        "inference_counts_sha256": sparse_hash(data["yI"]),
        "full_selected_counts_sha256": data["counts_hash"],
        "compound_cell_key_sha256": data["key_hash"],
        "development_patients": sorted(set(data["patients"])),
        "sealed_patients_accessed": False,
        "logical_isolation": "predictor receives inference counts and fold-training SCORE only; scorer receives fold-validation SCORE",
        "source_script_sha256": sha256_file(SOURCE_SCRIPT),
        "counts_loader_sha256": sha256_file(LOADER_DIR / "counts_loader_hdf5_csr_v1.py"),
    }
    (RUN / "inputs/INPUT_FREEZE.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
