import gzip
import os
from pathlib import Path
import h5py
import numpy as np

ROOT = Path(os.environ["PAPER1_EXTERNAL_INPUT_ROOT"])
H5 = ROOT / "downloads" / "GSE242299_all_cells_50236_33538.h5ad"

def dec(x): return x.decode() if isinstance(x, bytes) else str(x)

def sums(path):
    with gzip.open(path, "rt") as f:
        header = None
        out = None
        for line in f:
            if not line.strip() or line.startswith("%"):
                continue
            p = line.split()
            if header is None:
                header = tuple(map(int, p)); out = np.zeros(header[1], dtype=np.int64); continue
            if len(p) != 3: continue
            out[int(p[1])-1] += int(p[2])
    return out

with h5py.File(H5, "r") as f:
    o=f["obs"]; c=o["__categories"]
    cat=lambda k:np.array([dec(x) for x in c[k][:]],dtype=object)[o[k][:]]
    txt=lambda k:np.array([dec(x) for x in o[k][:]],dtype=object)
    lib=cat("library_name"); idx=np.array([int(x) for x in txt("_index")]); total=np.array([float(x) for x in txt("total_counts")])
    for target in ["N4_1","T3_1","T2_1"]:
        s=sums(ROOT/"raw_mtx"/next((ROOT/"raw_mtx").glob(f"*_{target}_matrix.mtx.gz")).name)
        r=np.where(lib==target)[0]; local=idx[r]%len(s); raw=s[local]
        print(target,"cells",len(r),"matches",int(np.sum(raw==total[r])),"raw_first",raw[:10].tolist(),"author_first",total[r][:10].tolist(),"ratio_median",float(np.median(raw/np.maximum(total[r],1))))
