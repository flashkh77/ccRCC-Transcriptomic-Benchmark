import csv
import hashlib
import os
from pathlib import Path

ROOT = Path(os.environ["PAPER1_R128_OUTPUT_ROOT"])
EXCLUDE = {"SHA256_MANIFEST.csv", "POSTRUN_SHA256_MANIFEST.csv", "delivery_no_predictions.tar.gz"}

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest().upper()

rows=[]
for path in sorted(p for p in ROOT.rglob("*") if p.is_file() and p.name not in EXCLUDE):
    rows.append({"relative_path":path.relative_to(ROOT).as_posix(),"bytes":path.stat().st_size,"sha256":digest(path)})
with (ROOT/"POSTRUN_SHA256_MANIFEST.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=["relative_path","bytes","sha256"]); w.writeheader(); w.writerows(rows)
print(f"POSTRUN_MANIFEST_ROWS={len(rows)}")
