from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN = Path(os.environ["CCRCC_RUN_ROOT"])


def savefig(fig, stem):
    for sub in ["pdf", "svg", "png_300dpi"]:
        (RUN / "figures" / sub).mkdir(parents=True, exist_ok=True)
    fig.savefig(RUN / "figures/pdf" / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(RUN / "figures/svg" / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(RUN / "figures/png_300dpi" / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def main():
    patient = pd.read_csv(RUN / "results/06_PATIENT_LEVEL_COMPARISON.csv")
    paired = pd.read_csv(RUN / "results/07_PAIRED_STATISTICAL_COMPARISON.csv")
    training = pd.read_csv(RUN / "results/02_SCVI_TRAINING.csv")
    decoder = pd.read_csv(RUN / "results/03_DECODER_CONVERGENCE.csv")
    ext_ready = pd.read_csv(RUN / "external_audit/reports/GSE178481_READINESS.csv")
    gene = pd.read_csv(RUN / "external_audit/reports/GSE178481_GENE_MATCH_AUDIT.csv")

    method_rows = []
    for model, d in patient.groupby("model"):
        method_rows.append({
            "model": model,
            "patients": d.patient_id.nunique(),
            "mean_NLL": d.NLL.mean(),
            "mean_Delta_B0": d.Delta_B0.mean(),
            "median_Delta_B0": d.Delta_B0.median(),
            "patients_improved_over_B0": int((d.Delta_B0 > 0).sum()) if model != "B0" else 0,
            "mean_relative_nll_improvement": d.relative_nll_improvement.mean(),
            "median_P_over_O": d.P_over_O.median(),
            "decoder_converged_folds": "NOT_APPLICABLE" if model == "B0" else ("HISTORICAL_NUMERICAL_LIMITATION" if model == "SVD128" else str(int((decoder.status == "CONVERGED").sum()))),
            "historical_status": "LOCKED_REFERENCE" if model == "SVD128" else ("NEW_LIMITED_BASELINE" if model == "SCVI128" else "FROZEN_BASELINE"),
        })
    pd.DataFrame(method_rows).to_csv(RUN / "06_METHOD_COMPARISON.csv", index=False, encoding="utf-8-sig")

    all_conv = bool((decoder.status == "CONVERGED").all())
    strict = str(paired.loc[0, "strict_replacement_status"]) == "PASS"
    final_status = "SCVI128_REPLACEMENT_SUPPORTED" if all_conv and strict else "BENCHMARK_COMPLETED_SCVI_NOT_SUPPORTED"
    scvi_patient = patient[patient.model == "SCVI128"]
    scvi_improved = int((scvi_patient.Delta_B0 > 0).sum())

    evidence = pd.DataFrame([
        {"claim_id": "C01", "claim": "Patient/gene isolation and B0-offset NB2 are reusable", "evidence": "nonfit tests; fold isolation; prediction lock; scorer access audit", "status": "SUPPORTED", "boundary": "GSE207493 development folds"},
        {"claim_id": "C02", "claim": "scVI128 improves on B0", "evidence": f"{scvi_improved}/14 patients", "status": "SUPPORTED" if scvi_improved >= 8 else "NOT_SUPPORTED", "boundary": "internal cross-validation only"},
        {"claim_id": "C03", "claim": "scVI128 materially exceeds SVD128", "evidence": f"mean paired difference={paired.loc[0, 'mean_paired_difference']:.6g}; 95% CI [{paired.loc[0, 'bootstrap95_low']:.6g}, {paired.loc[0, 'bootstrap95_high']:.6g}]", "status": "SUPPORTED" if strict else "NOT_SUPPORTED", "boundary": "does not revise external FAIL"},
        {"claim_id": "C04", "claim": "GSE242299 validates R128", "evidence": "historical frozen external run", "status": "FAIL_RETAINED", "boundary": "no rerun"},
        {"claim_id": "C05", "claim": "NMF representations passed the prior benchmark", "evidence": "historical frozen benchmark", "status": "FAIL_RETAINED", "boundary": "no new seed or retry"},
        {"claim_id": "C06", "claim": "GSE178481 is ready for frozen external prediction", "evidence": "INFERENCE 9833/11050; SCORE 2471/2734", "status": "CONDITIONAL_NOT_READY", "boundary": "gene-interface amendment and separate authorization required"},
    ])
    evidence.to_csv(RUN / "07_UPDATED_CLAIM_EVIDENCE_MATRIX.csv", index=False, encoding="utf-8-sig")

    # Figure 1: dataflow schematic
    fig, ax = plt.subplots(figsize=(10, 3.4)); ax.axis("off")
    boxes = [(0.03, "Train-fold\nINFERENCE counts"), (0.27, "SVD128 or\nscVI128"), (0.51, "Frozen B0-offset\nNB2 Newton-CG"), (0.75, "Locked validation\npredictions"), (0.91, "Independent\nSCORE scorer")]
    for x, label in boxes:
        ax.text(x, .5, label, ha="center", va="center", fontsize=10, bbox=dict(boxstyle="round,pad=.5", fc="#EAF2F8", ec="#1F618D"))
    for a, b in zip([.11,.35,.59,.82],[.20,.44,.68,.86]): ax.annotate("", xy=(b,.5), xytext=(a,.5), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_title("Leakage-controlled representation benchmark")
    savefig(fig, "Figure_1_Framework")

    # Figure 2: patient paired effects
    wide = patient.pivot(index="patient_id", columns="model", values="Delta_B0").sort_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = np.arange(len(wide))
    ax.plot(xs, wide.SVD128, "o-", label="SVD128", color="#1f77b4")
    ax.plot(xs, wide.SCVI128, "s-", label="scVI128", color="#d62728")
    ax.axhline(0, color="black", lw=.8); ax.set_xticks(xs); ax.set_xticklabels(wide.index, rotation=60, ha="right")
    ax.set_ylabel("Delta B0 (NLL / observation)"); ax.legend(frameon=False); ax.set_title("Patient-level predictive gain")
    savefig(fig, "Figure_2_Patient_Paired_Performance")

    # Figure 3: calibration
    fig, ax = plt.subplots(figsize=(7, 5))
    models = ["B0", "SVD128", "SCVI128"]
    vals = [patient.loc[patient.model == m, "P_over_O"].values for m in models]
    ax.boxplot(vals, tick_labels=models, showfliers=True); ax.axhline(1, color="black", lw=.8, ls="--")
    ax.set_ylabel("Predicted / observed total counts"); ax.set_title("Patient-level calibration")
    savefig(fig, "Figure_3_Calibration")

    # Figure 4: external gene-interface qualification
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(gene.gene_set, gene.coverage * 100, color=["#2ca02c", "#9467bd"])
    ax.axhline(100, color="black", lw=.8, ls="--"); ax.set_ylim(0, 105); ax.set_ylabel("Gene coverage (%)")
    ax.set_title("GSE178481 frozen-interface coverage")
    for i, v in enumerate(gene.coverage * 100): ax.text(i, v + 1, f"{v:.1f}%", ha="center")
    savefig(fig, "Figure_4_GSE178481_Qualification")

    pr = paired.iloc[0]
    report = f"""# Paper 1 final method benchmark review

Final status: `{final_status}`

## Internal scVI128 benchmark

- Four-fold scVI training completed with the frozen CPU configuration; no hyperparameter search was performed.
- NB2 decoder convergence: {int((decoder.status == 'CONVERGED').sum())}/4 folds.
- scVI128 improved over B0 in {scvi_improved}/14 patients.
- Paired scVI128 minus SVD128 mean Delta_B0: {pr['mean_paired_difference']:.8f}; median: {pr['median_paired_difference']:.8f}.
- Patient-bootstrap 95% interval: [{pr['bootstrap95_low']:.8f}, {pr['bootstrap95_high']:.8f}].
- Exact sign-flip p-value: {pr['exact_signflip_p']:.6g}.
- Patients favouring scVI128: {int(pr['patients_scvi_better'])}/14.
- Frozen practical-effect gate (0.0025 NLL/observation): {pr['practical_effect_status']}.
- Strict replacement decision: {pr['strict_replacement_status']}.

The comparison is internal cross-validation evidence. It does not overwrite the sealed holdout or GSE242299 external FAIL.

## GSE178481 qualification

- Raw author count matrices: 26 libraries, 157,881 cells, 32,738 genes; finite nonnegative integer UMI counts.
- Author annotations: 157,881/157,881 mapped; 9,066 author Tumor cells.
- INFERENCE coverage: 9,833/11,050 (88.986%).
- SCORE coverage: 2,471/2,734 (90.380%).
- Decision: `CONDITIONAL_NOT_READY_FOR_EXTERNAL_PREDICTION`.

No external prediction was run. A future execution requires an independently approved missing-gene interface amendment and a new explicit authorization.

## Paper-level decision

This final limited benchmark does not reopen failed NMF or joint-model branches. SVD128 remains the locked reference unless the strict replacement gate above passed. The manuscript should report scVI128 as a modern, leakage-controlled comparator, preserve GSE242299 as a negative external result, and present GSE178481 only as a qualified-but-interface-incompatible candidate.
"""
    (RUN / "08_FINAL_METHOD_BENCHMARK_REVIEW_ZH.md").write_text(report, encoding="utf-8")

    env = {
        "scvi_tools": "1.5.3", "torch": "2.15.0+cpu", "python": "3.12.16",
        "cpu_only": True, "folds": 4, "training_patients": 14,
        "training_elapsed_seconds_sum": float(training.elapsed_seconds.sum()),
        "decoder_elapsed_seconds_sum": float(decoder.elapsed_seconds.sum()),
        "training_metric_status": "NOT_AVAILABLE_LOGGER_DISABLED",
    }
    (RUN / "09_ENVIRONMENT_AND_RESOURCE_SUMMARY.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    manifest = []
    for p in sorted(RUN.rglob("*")):
        if p.is_file() and p.name != "10_SHA256_MANIFEST.csv" and "downloads" not in p.parts and "__pycache__" not in p.parts:
            manifest.append({"relative_path": p.relative_to(RUN).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)})
    pd.DataFrame(manifest).to_csv(RUN / "10_SHA256_MANIFEST.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({"final_status": final_status, "manifest_files": len(manifest)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
