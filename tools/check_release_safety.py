from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {".h5ad", ".h5", ".hdf5", ".mtx", ".parquet", ".loom", ".rds", ".pt", ".pth", ".ckpt"}
FORBIDDEN_NAME_TOKENS = {"private_key", "id_rsa", "id_ed25519", "password", "credential", "token"}
PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\"),
    re.compile(r"/home/[A-Za-z0-9_.-]+/"),
    re.compile(r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
]

problems: list[str] = []
for path in sorted(p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts):
    low = path.name.lower()
    if path.suffix.lower() in FORBIDDEN_SUFFIXES or any(token in low for token in FORBIDDEN_NAME_TOKENS):
        problems.append(f"FORBIDDEN_FILE:{path.relative_to(ROOT).as_posix()}")
        continue
    if path.suffix.lower() in {".npz", ".png", ".pdf"}:
        continue
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for pattern in PATH_PATTERNS:
        if pattern.search(text):
            problems.append(f"FORBIDDEN_CONTENT:{path.relative_to(ROOT).as_posix()}:{pattern.pattern}")

if problems:
    print("\n".join(problems))
    raise SystemExit(1)
print("PASS: no restricted matrices, model weights, credentials, private keys, or personal absolute paths detected")
