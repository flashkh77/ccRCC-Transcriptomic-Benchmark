# ccRCC Transcriptomic Benchmark

Private submission repository for the Paper 1 V5.2 production code used to evaluate leakage-controlled, cross-patient prediction of masked single-cell RNA expression in clear-cell renal cell carcinoma (ccRCC).

This repository contains the actual production modules, frozen numerical contracts, patient/gene isolation checks, representation builders, B0-offset NB2 decoder, independent scoring/calibration code, external-input audit code, aggregate locked results and non-fitting regression tests. It does **not** contain raw patient expression matrices, sealed score matrices, per-cell predictions, SSH material or restricted model weights.

## Scientific question

Can a learned tumor-cell transcriptomic representation add reproducible cross-patient predictive information beyond a training-only B0 expression baseline, while keeping patients and masked genes isolated?

The repository preserves both positive and negative evidence. It is not a vehicle for selecting a new model after external evaluation.

## Repository structure

```text
src/paper1_bib/                 reusable input, isolation, representation,
                                NB2 decoder, scoring and calibration modules
src/production_bridge.py        static consistency bridge to frozen production math
production/                     original production entry points, organized by stage
configs/                        frozen scVI128 and R128-Newton numerical contracts
frozen_interface/               four-fold indices and frozen gene orders; no expression
tests/                          deterministic non-fitting regression checks
results/aggregate/              locked aggregate/patient-coded result summaries
docs/                           data contract, provenance and result boundaries
```

## Frozen methods

- Patients and genes are isolated before representation learning or supervised decoding.
- B0 is estimated from the training fold.
- Residual predictions use a B0-offset NB2 model: `mu = mu_B0 * exp(z @ beta)`.
- R128 uses 128-dimensional training-fold SVD features and protected Newton-CG decoding.
- scVI128 is the only modern learned-representation comparator and is trained on training-fold `INFERENCE_GENES` only.
- `SCORE_GENES` are read only by the independent scorer after prediction locking.
- Frozen maximum decoder iterations: 120; ridge lambda: 1.0; no post hoc tuning.

The exact scVI128 and R128 numerical contracts are in [`configs/`](configs/).

## Installation

Core static checks:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements-core.txt
```

For the scVI comparator, use the separately locked CPU environment:

```bash
python -m pip install -r requirements-scvi.txt
```

No installation command downloads study data or model weights.

## Non-fitting verification

These commands do not train, predict or score patient data:

```bash
python tests/test_nonfit_modules.py
python tests/test_production_bridge_consistency.py
python tests/test_scvi_nonfit.py
```

Expected results for the first two suites are `PASS 9/9` and 11/11 checks, respectively. The scVI test requires the scVI environment.

## Data contract and execution

Data are not bundled. See [`docs/DATA_AND_EXECUTION_CONTRACT.md`](docs/DATA_AND_EXECUTION_CONTRACT.md). Production scripts require explicit environment variables or command-line paths; repository code contains no personal workstation or cloud account paths.

The four fold-index files and the frozen `INFERENCE_GENES`/`SCORE_GENES` orders are included because they contain no expression values. Before any authorized execution, verify [`SHA256_MANIFEST.tsv`](SHA256_MANIFEST.tsv) and the controlled input hashes documented in the accompanying internal archive.

## Data sources

- GSE207493: primary ccRCC single-cell RNA cohort used for development and the pre-specified four-patient same-cohort holdout.
- GSE242299: independent external ccRCC cohort used once for frozen external validation.
- GSE178481: audited as a second candidate but remained `NOT_EVALUATED`; no external prediction was run.

Public-data availability does not by itself authorize redistribution of processed patient-level matrices. Obtain public source data from the original repositories and follow the applicable institutional and repository terms.

## Locked scientific results

- R128-Newton passed the same-cohort sealed holdout under the frozen contract.
- GSE242299 external validation remained `FAIL_EXTERNAL_VALIDATION`: 5/8 patients improved, below the pre-specified 7/8 gate.
- scVI128 improved over B0 in 14/14 development patients but improved over SVD128 in 0/14; its decoder met the strict convergence contract in 0/4 folds.
- Historical NMF branches retain their numerical failures and were not reopened.
- GSE178481 remains `NOT_EVALUATED` because the complete frozen gene interface was not established.

See [`docs/HISTORICAL_RESULTS_BOUNDARY.md`](docs/HISTORICAL_RESULTS_BOUNDARY.md). These aggregate results must not be interpreted as authorization to refit, change thresholds or rerun an external cohort.

## Privacy and release status

This repository is intentionally **Private**. No public release is authorized. Model checkpoints are retained only in the restricted internal archive, not in GitHub. The repository is prepared for manuscript peer review and reproducibility inspection.

## License

No public reuse license is granted at this stage. See [`LICENSE.md`](LICENSE.md).
