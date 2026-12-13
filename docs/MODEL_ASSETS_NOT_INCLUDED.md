# Model assets not included

The private GitHub repository intentionally excludes all `.pt`, `.pth`, `.ckpt` and production model-checkpoint files, including:

- four scVI128 encoder/model checkpoints;
- four scVI128 NB2 decoder checkpoints;
- four SVD128 production checkpoints;
- four R128-Newton fold checkpoints;
- the final 14-patient R128-Newton external-prediction reference.

These assets remain in the restricted internal `PRIVATE_MODEL_AND_EVIDENCE_ARCHIVE`, where their source and archive SHA256 values were verified. Their absence from GitHub prevents accidental redistribution and does not alter the frozen aggregate result tables included here.

The included `FOLD_*_INDEX.npz` files are split-definition metadata only; they contain no expression counts or model parameters.
