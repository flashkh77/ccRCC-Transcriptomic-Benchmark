"""Non-mutating bridge between the frozen production code and six reference modules."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = ROOT / "production" / "scvi" / "framework.py"
REFERENCE = ROOT / "src"
sys.path.insert(0, str(REFERENCE))

from paper1_bib import calibration, data_input, isolation, nb2_decoder, representation, scoring


def load_frozen_production_framework():
    spec = importlib.util.spec_from_file_location("paper1_frozen_production_framework", PRODUCTION)
    if spec is None or spec.loader is None:
        raise RuntimeError("PRODUCTION_FRAMEWORK_LOAD_FAILED")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def module_registry() -> dict:
    return {
        "data_input": data_input,
        "patient_gene_isolation": isolation,
        "representation": representation,
        "nb2_decoder": nb2_decoder,
        "independent_scoring": scoring,
        "calibration": calibration,
        "production_framework": load_frozen_production_framework(),
    }
