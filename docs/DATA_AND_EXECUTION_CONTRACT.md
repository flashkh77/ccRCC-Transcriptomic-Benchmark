# Data and execution contract

## Isolation boundary

1. The outer split is by patient.
2. Representation learning, centering/scaling, dispersion estimation and ridge decoding use training patients only.
3. Representation learning reads `INFERENCE_GENES` only.
4. Validation prediction does not read `SCORE_GENES`, validation total score-gene UMI or any score-derived metadata.
5. The independent scorer reads sealed score counts only after prediction hashes are locked.

## Included non-expression interfaces

- `frozen_interface/folds/FOLD_1_INDEX.npz` through `FOLD_4_INDEX.npz`.
- `frozen_interface/genes/INFERENCE_GENES.txt`.
- `frozen_interface/genes/SCORE_GENES.txt`.

These files define membership and gene order but contain no expression matrix.

## Required controlled inputs

Production stages require separately controlled assets, including the frozen GSE207493 count object, the final R128 reference for external prediction, and external-cohort inference/score matrices. They are intentionally absent from GitHub. Their SHA256 values and access controls are maintained in the restricted internal archive.

## Path configuration

The release copy replaces personal absolute paths with required environment variables. Examples include:

- `CCRCC_LOCAL_ROOT`
- `CCRCC_RUN_ROOT`
- `PAPER1_ATLAS_OUTPUT_ROOT`
- `PAPER1_GSE207493_RAW_ROOT`
- `PAPER1_B0_OFFSET_ROOT`
- `PAPER1_R128_OUTPUT_ROOT`
- `PAPER1_EXTERNAL_INPUT_ROOT`
- `PAPER1_R128_REFERENCE`
- `PAPER1_INFERENCE_GENES`
- `PAPER1_SCORE_GENES`

The scientific algorithms and frozen numerical parameters are unchanged; only machine-specific path binding is externalized.

## Safety

Do not run training, prediction or scoring simply to test installation. Use the non-fitting tests in `tests/`. Any new scientific execution requires a separate pre-specified authorization and input-hash gate.
