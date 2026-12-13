# Historical result boundary

This repository preserves existing conclusions and does not reopen completed branches.

| Evidence item | Locked status | Interpretation boundary |
|---|---|---|
| Same-cohort four-patient R128 holdout | PASS under frozen contract | Same-cohort holdout, not an external cohort |
| GSE242299 external R128 validation | FAIL_EXTERNAL_VALIDATION; 5/8 improved | Must remain a negative external result |
| scVI128 vs B0 | 14/14 improved | Development cross-validation only |
| scVI128 vs SVD128 | 0/14 improved; mean paired difference -0.00644184 | Does not replace SVD128 |
| scVI decoder strict convergence | 0/4 folds | Numerical limitation retained |
| NMF representation branches | Historical failures retained | No seed addition or retry |
| GSE178481 | NOT_EVALUATED | Qualification/interface work only; no prediction |

No aggregate table in this repository is a substitute for the locked internal audit trail. Negative findings must be reported alongside positive findings.
