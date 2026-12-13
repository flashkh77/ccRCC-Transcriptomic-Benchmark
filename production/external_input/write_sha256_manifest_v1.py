import csv
import hashlib
import os
from pathlib import Path

ROOT = Path(os.environ["PAPER1_EXTERNAL_INPUT_ROOT"])

paths = [
    ROOT / "01_EXTERNAL_DATA_MANIFEST.csv",
    ROOT / "02_LIBRARY_PATIENT_MAPPING.csv",
    ROOT / "03_BARCODE_MAPPING_AUDIT.csv",
    ROOT / "04_EXTERNAL_TUMOR_CELL_COUNTS.csv",
    ROOT / "05_GENE_INTERFACE_VALIDATION.csv",
    ROOT / "06_COUNTS_INTEGRITY_REPORT.md",
    ROOT / "07_FROZEN_MODEL_COMPATIBILITY.md",
    ROOT / "08_EXTERNAL_EXECUTION_READINESS_ZH.md",
]
paths += sorted((ROOT / "scripts").glob("*.py"))
paths += sorted((ROOT / "audit").glob("*.json"))
paths += sorted((ROOT / "audit").glob("*.csv"))
paths += sorted((ROOT / "audit").glob("*.gz"))
paths += [
    ROOT / "external_input" / "predictor_input" / "GSE242299_TUMOR_INFERENCE_COUNTS.npz",
    ROOT / "external_input" / "predictor_input" / "GSE242299_TUMOR_CELL_METADATA.csv",
    ROOT / "external_input" / "predictor_input" / "INFERENCE_GENES.txt",
    ROOT / "external_input" / "scorer_sealed" / "GSE242299_TUMOR_SCORE_COUNTS_SEALED.npz",
    ROOT / "external_input" / "scorer_sealed" / "SCORE_GENES.txt",
]
run_dirs = sorted((ROOT / "runs").glob("GSE242299_external_input_*"))
if run_dirs:
    run = run_dirs[0]
    paths += [run / "stage_ledger.tsv", run / "config" / "run_config.json", run / "logs" / "blocker_ledger.tsv"]

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):
            h.update(b)
    return h.hexdigest().upper()

seen=set(); rows=[]
for p in paths:
    if not p.exists() or p in seen: continue
    seen.add(p)
    rows.append({"relative_path":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size,"sha256":digest(p)})
with (ROOT/"SHA256_MANIFEST.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=["relative_path","bytes","sha256"]); w.writeheader(); w.writerows(rows)
print(f"rows={len(rows)}")
