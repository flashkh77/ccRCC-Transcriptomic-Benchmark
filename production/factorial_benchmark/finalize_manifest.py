from __future__ import annotations
import hashlib
import os
from pathlib import Path
import pandas as pd

RUN=Path(os.environ.get("CCRCC_RUN_ROOT",Path(__file__).resolve().parents[1]))

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest().upper()

ledger=pd.read_csv(RUN/"stage_ledger.tsv",sep="\t",dtype=str).fillna("NA")
ledger.loc[ledger.stage=="S7",["status","evidence","note"]]=["FAILED","VALIDATION.json","Execution completed once; frozen numerical/NMF gates failed"]
ledger.to_csv(RUN/"stage_ledger.tsv",sep="\t",index=False)
rows=[]
for path in sorted(p for p in RUN.rglob("*") if p.is_file() and p.name!="SHA256_MANIFEST.csv"):
    rows.append({"relative_path":str(path.relative_to(RUN)).replace("\\","/"),"bytes":path.stat().st_size,"sha256":sha(path)})
pd.DataFrame(rows).to_csv(RUN/"SHA256_MANIFEST.csv",index=False,encoding="utf-8-sig")
check=pd.read_csv(RUN/"SHA256_MANIFEST.csv")
assert all(sha(RUN/r.relative_path)==r.sha256 for r in check.itertuples())
print(f"MANIFEST_PASS {len(check)}/{len(check)}")
