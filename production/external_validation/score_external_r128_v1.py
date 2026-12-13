from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.special import gammaln


RUN = Path(__file__).resolve().parents[1]
AUDIT = Path(os.environ["PAPER1_EXTERNAL_INPUT_ROOT"])
REFERENCE = Path(os.environ["PAPER1_R128_REFERENCE"])
SCORE_DIR = AUDIT / "external_input" / "scorer_sealed"
SCORE_COUNTS = SCORE_DIR / "GSE242299_TUMOR_SCORE_COUNTS_SEALED.npz"
SCORE_GENES = SCORE_DIR / "SCORE_GENES.txt"
CANONICAL_SCORE_GENES = Path(os.environ["PAPER1_SCORE_GENES"])
EXPECTED_SCORE_FILE_SHA = "3367BE538EA1624C6CB7336BDA3CF70E0C60A728D28C7714C5FB09B899FE1A25"
EXPECTED_EXTERNAL_SCORE_GENE_SHA = "46CAE4D9BFF6AC0DBF89190ECA741AE0C2003092140335966E03AB41E5418EA5"
EXPECTED_CANONICAL_SCORE_GENE_SHA = "2035A267CC9DB78BCDAEDB5AE6A3C5F650FECD3E9111A135ED4D3D546BCC1939"
EXPECTED_REFERENCE_SHA = "AF62EB62CD0635B1029458A856B2AC5988E19066C24C05BE40D3C6A12FE48A07"
PATIENTS = ["P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def nb2_metrics(y: sp.csr_matrix, mu: np.ndarray, theta: float) -> dict:
    n, g = y.shape
    nll_sum = obs_sum = pred_sum = zero_nll = 0.0
    zero_n = 0
    for start in range(0, n, 256):
        stop = min(n, start + 256)
        yy = y[start:stop].toarray().astype(np.float64)
        mm = np.asarray(mu[start:stop], np.float64)
        if not np.all(np.isfinite(mm)) or np.any(mm <= 0):
            raise FloatingPointError("INVALID_MU_FOR_SCORING")
        logp = (gammaln(yy + theta) - gammaln(theta) - gammaln(yy + 1.0)
                + theta * (np.log(theta) - np.log(theta + mm))
                + yy * (np.log(mm) - np.log(theta + mm)))
        nll = -logp
        nll_sum += float(nll.sum())
        obs_sum += float(yy.sum())
        pred_sum += float(mm.sum())
        zero = yy == 0
        zero_nll += float(nll[zero].sum())
        zero_n += int(zero.sum())
    return {
        "nll_per_observation": nll_sum / (n * g),
        "observed_total": obs_sum,
        "predicted_total": pred_sum,
        "predicted_over_observed": pred_sum / max(obs_sum, 1e-300),
        "zero_count_nll": zero_nll / max(zero_n, 1),
    }


def savefig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(RUN / "figures" / f"{name}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(RUN / "figures" / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    started = time.time()
    lock_path = RUN / "predictions" / "PREDICTION_LOCK.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    pred_path = Path(lock["prediction_path"])
    hash_before = sha256(pred_path)
    if lock["status"] != "PREDICTION_LOCKED" or hash_before != lock["prediction_sha256"]:
        raise RuntimeError("LOCKED_PREDICTION_HASH_MISMATCH")
    if sha256(REFERENCE) != EXPECTED_REFERENCE_SHA:
        raise RuntimeError("REFERENCE_HASH_MISMATCH")
    if sha256(SCORE_COUNTS) != EXPECTED_SCORE_FILE_SHA or sha256(SCORE_GENES) != EXPECTED_EXTERNAL_SCORE_GENE_SHA:
        raise RuntimeError("SEALED_SCORE_HASH_MISMATCH")
    if sha256(CANONICAL_SCORE_GENES) != EXPECTED_CANONICAL_SCORE_GENE_SHA:
        raise RuntimeError("CANONICAL_SCORE_GENE_HASH_MISMATCH")

    score_genes = [x.strip() for x in SCORE_GENES.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    canonical_score_genes = [x.strip() for x in CANONICAL_SCORE_GENES.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    if len(score_genes) != 2734 or len(set(score_genes)) != 2734:
        raise RuntimeError("SCORE_GENE_CONTRACT_FAILURE")
    if score_genes != canonical_score_genes:
        raise RuntimeError("SCORE_GENE_CONTENT_OR_ORDER_MISMATCH")
    y = sp.load_npz(SCORE_COUNTS).tocsr()
    if y.shape != (3008, 2734) or y.dtype != np.int32 or y.nnz != 347052 or np.any(y.data < 0):
        raise RuntimeError("SEALED_SCORE_COUNTS_INVALID")

    with np.load(pred_path, allow_pickle=False) as pred:
        keys = np.asarray(pred["compound_cell_key"]).astype(str)
        patients = np.asarray(pred["patient_id"]).astype(str)
        b0_all = np.asarray(pred["B0"], np.float64)
        r128_all = np.asarray(pred["R128_NEWTON"], np.float64)
        theta_pred = float(pred["theta"])
    if len(np.unique(keys)) != 3008 or set(patients) != set(PATIENTS):
        raise RuntimeError("PREDICTION_KEY_OR_PATIENT_FAILURE")
    with np.load(REFERENCE, allow_pickle=False) as ref:
        theta = float(ref["theta"])
        rate0 = np.asarray(ref["rate0"], np.float64)
    if theta != theta_pred:
        raise RuntimeError("THETA_MISMATCH")
    q1, q2 = np.quantile(rate0, [1.0 / 3.0, 2.0 / 3.0])
    gene_masks = {"low_gene": rate0 <= q1, "high_gene": rate0 >= q2}

    patient_rows = []
    strata_rows = []
    for patient in PATIENTS:
        idx = np.flatnonzero(patients == patient)
        if idx.size == 0:
            raise RuntimeError(f"EMPTY_EXTERNAL_PATIENT:{patient}")
        yp = y[idx]
        row = {"patient_id": patient, "n_cells": int(idx.size), "theta": theta, "technical_status": "PASS"}
        for model, mu_all in (("B0", b0_all), ("R128_NEWTON", r128_all)):
            mu = mu_all[idx]
            met = nb2_metrics(yp, mu, theta)
            row[f"{model}_NLL"] = met["nll_per_observation"]
            row[f"{model}_observed_total"] = met["observed_total"]
            row[f"{model}_predicted_total"] = met["predicted_total"]
            row[f"{model}_predicted_over_observed"] = met["predicted_over_observed"]
            row[f"{model}_zero_count_NLL"] = met["zero_count_nll"]
            strata_rows.append({"patient_id": patient, "model": model, "stratum": "zero_observation", "NLL": met["zero_count_nll"]})
            for stratum, mask in gene_masks.items():
                sm = nb2_metrics(yp[:, mask], mu[:, mask], theta)
                row[f"{model}_{stratum}_NLL"] = sm["nll_per_observation"]
                strata_rows.append({"patient_id": patient, "model": model, "stratum": stratum, "NLL": sm["nll_per_observation"]})
        row["Delta_B0"] = row["B0_NLL"] - row["R128_NEWTON_NLL"]
        row["improved_vs_B0"] = bool(row["Delta_B0"] > 0)
        patient_rows.append(row)

    pdf = pd.DataFrame(patient_rows)
    sdf = pd.DataFrame(strata_rows)
    pdf.to_csv(RUN / "tables" / "EXTERNAL_PATIENT_LEVEL_RESULTS.csv", index=False, encoding="utf-8-sig")
    sdf.to_csv(RUN / "tables" / "EXTERNAL_EXPRESSION_STRATA_RESULTS.csv", index=False, encoding="utf-8-sig")
    mean_delta = float(pdf["Delta_B0"].mean())
    median_delta = float(pdf["Delta_B0"].median())
    improved = int(pdf["improved_vs_B0"].sum())
    sign_p = 9.0 / 256.0 if improved >= 7 else float(sum(math.comb(8, k) for k in range(improved, 9)) / 256.0)
    passed = mean_delta > 0 and median_delta > 0 and improved >= 7
    decision = "PASS_EXTERNAL_VALIDATION" if passed else "FAIL_EXTERNAL_VALIDATION"
    gate = {
        "decision": decision,
        "technical_patients_evaluable": 8,
        "required_technical_patients": 8,
        "mean_delta_B0": mean_delta,
        "median_delta_B0": median_delta,
        "patients_improved_vs_B0": improved,
        "required_improved_patients": 7,
        "one_sided_sign_test_p": sign_p,
        "scientific_gate_pass": passed,
        "prediction_sha256": hash_before,
        "prediction_hash_verified_before_scoring": True,
        "prediction_hash_unchanged_after_scoring": sha256(pred_path) == hash_before,
        "external_patient_set": PATIENTS,
        "automatic_next_stage": False,
    }
    write_json(RUN / "scoring" / "EXTERNAL_VALIDATION_GATE.json", gate)
    write_json(RUN / "logs" / "SCORER_ACCESS_AUDIT.json", {
        "process": "independent_scorer",
        "prediction_hash_verified_before_score_access": True,
        "prediction_sha256": hash_before,
        "score_scope": "SCORE_GENES_ONLY",
        "score_counts_file": str(SCORE_COUNTS),
        "score_counts_sha256": EXPECTED_SCORE_FILE_SHA,
        "external_score_gene_file_sha256": EXPECTED_EXTERNAL_SCORE_GENE_SHA,
        "canonical_score_gene_file_sha256": EXPECTED_CANONICAL_SCORE_GENE_SHA,
        "score_gene_content_and_order_match": True,
        "inference_counts_loaded_by_scorer": False,
        "patients": PATIENTS,
    })

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = ["#1B9E77" if x > 0 else "#D95F02" for x in pdf["Delta_B0"]]
    ax.bar(pdf["patient_id"], pdf["Delta_B0"], color=colors)
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("Delta B0 (NLL B0 - NLL R128)")
    ax.set_title("External patient-level masked-expression prediction")
    savefig(fig, "FIG7B_EXTERNAL_PATIENT_DELTA")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(pdf)); width = 0.36
    ax.bar(x - width / 2, pdf["B0_predicted_over_observed"], width, label="B0", color="#7570B3")
    ax.bar(x + width / 2, pdf["R128_NEWTON_predicted_over_observed"], width, label="R128-Newton", color="#1B9E77")
    ax.axhline(1, color="black", ls="--", lw=1)
    ax.set_xticks(x, pdf["patient_id"]); ax.set_ylabel("Predicted / observed total"); ax.legend(frameon=False)
    ax.set_title("External count calibration")
    savefig(fig, "FIG7C_EXTERNAL_CALIBRATION")

    summary = sdf.groupby(["stratum", "model"], as_index=False)["NLL"].mean()
    order = ["zero_observation", "low_gene", "high_gene"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(3)
    for off, model, color in [(-0.18, "B0", "#7570B3"), (0.18, "R128_NEWTON", "#1B9E77")]:
        vals = [float(summary[(summary.stratum == s) & (summary.model == model)]["NLL"].iloc[0]) for s in order]
        ax.bar(x + off, vals, 0.36, label=model.replace("_", "-"), color=color)
    ax.set_xticks(x, ["Zero observations", "Low-rate genes", "High-rate genes"])
    ax.set_ylabel("Patient-equal mean NB2 NLL"); ax.legend(frameon=False); ax.set_title("External performance by expression stratum")
    savefig(fig, "FIG7D_EXTERNAL_EXPRESSION_STRATA")

    fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.axis("off")
    rows = [["All patients evaluable", "8/8", "PASS"], ["Mean Delta > 0", f"{mean_delta:.6g}", "PASS" if mean_delta > 0 else "FAIL"], ["Median Delta > 0", f"{median_delta:.6g}", "PASS" if median_delta > 0 else "FAIL"], ["Patients improved", f"{improved}/8", "PASS" if improved >= 7 else "FAIL"], ["Final", decision, "PASS" if passed else "FAIL"]]
    table = ax.table(cellText=rows, colLabels=["Gate", "Observed", "Status"], loc="center", cellLoc="center")
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1, 1.5)
    ax.set_title("Pre-frozen external validation gate", pad=12)
    savefig(fig, "FIG7E_EXTERNAL_GATE_SUMMARY")

    resource = pd.DataFrame([{
        "stage": "independent_scoring_and_figures", "elapsed_seconds": time.time() - started,
        "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "cpu_only": True,
    }])
    resource.to_csv(RUN / "tables" / "RESOURCE_USAGE.csv", index=False, encoding="utf-8-sig")

    report = f"""# GSE242299 R128-Newton外部验证科学报告

最终状态：`{decision}`。

## 冻结执行边界

- 外部数据：GSE242299作者H5AD `X`经输入审计确认的raw UMI；P2–P9全部3,008个作者Tumor细胞。
- Predictor只读取11,050个INFERENCE_GENES；预测文件在Scorer读取2,734个SCORE_GENES前已锁定SHA256：`{hash_before}`。
- checkpoint、SVD、训练集标准化、B0 rate、beta及theta均保持冻结；theta=`{theta:.16g}`。
- 未使用逐库RAW缺陷删除任何患者或细胞；未调参、重跑、再拟合或上传西柚云。

## 主要终点

- 8/8患者技术可评价。
- 患者等权平均Delta_B0：`{mean_delta:.10g}`。
- 患者中位Delta_B0：`{median_delta:.10g}`。
- 改善患者：`{improved}/8`。
- 预冻结7/8符号证据门的单侧p值：`{sign_p:.8g}`。
- 科学门判定：`{decision}`。

Delta_B0定义为患者内所有合格细胞和2,734个评分基因上的`NLL_B0 - NLL_R128`；正值表示R128优于B0。总体为患者等权汇总，不按细胞数加权。

## 患者级结果

{pdf[["patient_id","n_cells","B0_NLL","R128_NEWTON_NLL","Delta_B0","B0_predicted_over_observed","R128_NEWTON_predicted_over_observed"]].to_markdown(index=False)}

## 解释边界

本结果是来源独立队列上的冻结预测验证，不是重新训练结果。作者Tumor标签定义、平台差异以及GEO逐库RAW文件缺陷仍是限制；但规范H5AD输入自身已通过raw-UMI完整性审计，且所有预注册患者均保留。无论本次门结果如何，按授权均停止，不自动启动新模型开发或另一轮外部验证。
"""
    (RUN / "06_EXTERNAL_VALIDATION_REVIEW_ZH.md").write_text(report, encoding="utf-8")
    print(json.dumps({"status": decision, "mean_delta": mean_delta, "median_delta": median_delta, "improved": improved, "elapsed_seconds": time.time() - started}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write_json(RUN / "logs" / "SCORER_FAILURE.json", {"status": "SCORING_FAILED", "error": repr(exc)})
        raise
