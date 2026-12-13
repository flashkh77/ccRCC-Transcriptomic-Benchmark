from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RUN = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def savefig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(RUN / "figures" / f"{name}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(RUN / "figures" / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    started = time.time()
    # This finalizer deliberately reads only already locked scoring outputs.
    patient_path = RUN / "tables" / "EXTERNAL_PATIENT_LEVEL_RESULTS.csv"
    strata_path = RUN / "tables" / "EXTERNAL_EXPRESSION_STRATA_RESULTS.csv"
    gate_path = RUN / "scoring" / "EXTERNAL_VALIDATION_GATE.json"
    lock_path = RUN / "predictions" / "PREDICTION_LOCK.json"
    pdf = pd.read_csv(patient_path, encoding="utf-8-sig")
    sdf = pd.read_csv(strata_path, encoding="utf-8-sig")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if len(pdf) != 8 or set(pdf.patient_id) != {"P2","P3","P4","P5","P6","P7","P8","P9"}:
        raise RuntimeError("LOCKED_PATIENT_TABLE_INVALID")
    if sha256(Path(lock["prediction_path"])) != gate["prediction_sha256"]:
        raise RuntimeError("PREDICTION_CHANGED_AFTER_SCORING")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10.5, 3.3)); ax.axis("off")
    boxes = [(0.02,"Frozen R128-Newton\n14-patient reference"),(0.27,"GSE242299 predictor\n3,008 Tumor cells\nINFERENCE only"),(0.53,"Prediction locked\nSHA256 before scoring"),(0.77,"Independent scorer\nSCORE only\n8 patient-level gates")]
    for x, label in boxes:
        ax.add_patch(plt.Rectangle((x,0.32),0.2,0.38,facecolor="#E8F3F8",edgecolor="#2C7FB8",lw=1.5))
        ax.text(x+0.1,0.51,label,ha="center",va="center",fontsize=9)
    for x in (0.22,0.47,0.72): ax.annotate("",xy=(x+0.045,0.51),xytext=(x,0.51),arrowprops=dict(arrowstyle="->",lw=1.4,color="#444444"))
    ax.text(0.5,0.12,"No external refitting, recalibration, tuning, or patient exclusion",ha="center",va="center",color="#7A1F1F")
    ax.set_title("Frozen external validation workflow",fontweight="bold")
    savefig(fig,"FIG7A_EXTERNAL_VALIDATION_WORKFLOW")

    fig, ax = plt.subplots(figsize=(8.5,4.8))
    colors=["#1B9E77" if x>0 else "#D95F02" for x in pdf.Delta_B0]
    ax.bar(pdf.patient_id,pdf.Delta_B0,color=colors); ax.axhline(0,color="black",lw=1)
    ax.set_ylabel("Delta B0 (NLL B0 - NLL R128)"); ax.set_title("External patient-level masked-expression prediction")
    savefig(fig,"FIG7B_EXTERNAL_PATIENT_DELTA")

    fig, ax = plt.subplots(figsize=(8.5,4.8)); x=np.arange(len(pdf)); w=0.36
    ax.bar(x-w/2,pdf.B0_predicted_over_observed,w,label="B0",color="#7570B3")
    ax.bar(x+w/2,pdf.R128_NEWTON_predicted_over_observed,w,label="R128-Newton",color="#1B9E77")
    ax.axhline(1,color="black",ls="--",lw=1); ax.set_xticks(x,pdf.patient_id); ax.set_ylabel("Predicted / observed total"); ax.legend(frameon=False); ax.set_title("External count calibration")
    savefig(fig,"FIG7C_EXTERNAL_CALIBRATION")

    summary=sdf.groupby(["stratum","model"],as_index=False).NLL.mean(); order=["zero_observation","low_gene","high_gene"]
    fig, ax=plt.subplots(figsize=(8.5,4.8)); x=np.arange(3)
    for off,model,color in [(-.18,"B0","#7570B3"),(.18,"R128_NEWTON","#1B9E77")]:
        vals=[float(summary[(summary.stratum==s)&(summary.model==model)].NLL.iloc[0]) for s in order]
        ax.bar(x+off,vals,.36,label=model.replace("_","-"),color=color)
    ax.set_xticks(x,["Zero observations","Low-rate genes","High-rate genes"]); ax.set_ylabel("Patient-equal mean NB2 NLL"); ax.legend(frameon=False); ax.set_title("External performance by expression stratum")
    savefig(fig,"FIG7D_EXTERNAL_EXPRESSION_STRATA")

    fig, ax=plt.subplots(figsize=(8.5,3.8)); ax.axis("off")
    rows=[["All patients evaluable","8/8","PASS"],["Mean Delta > 0",f"{gate['mean_delta_B0']:.6g}","PASS"],["Median Delta > 0",f"{gate['median_delta_B0']:.6g}","PASS"],["Patients improved",f"{gate['patients_improved_vs_B0']}/8","FAIL"],["Final",gate['decision'],"FAIL"]]
    tab=ax.table(cellText=rows,colLabels=["Gate","Observed","Status"],loc="center",cellLoc="center"); tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1,1.5); ax.set_title("Pre-frozen external validation gate",pad=12)
    savefig(fig,"FIG7E_EXTERNAL_GATE_SUMMARY")

    (RUN / "00_EXECUTION_AUTHORIZATION_AND_SCOPE.md").write_text("""# 执行授权与边界\n\n用户明确批准在本地CPU上，以GSE242299作者H5AD X为规范raw-UMI来源，对P2–P9全部3,008个作者Tumor细胞执行一次冻结R128-Newton预测与独立评分。Predictor仅可读取INFERENCE_GENES；预测SHA256锁定后Scorer方可读取SCORE_GENES。禁止调参、重跑、云端上传及后续模型开发。\n\n本运行遵守上述边界。初次预测前置检查因外部基因列表文本换行编码导致文件字节哈希不同而停止；在证明外部列表与冻结列表内容及顺序逐项一致后完成预测。独立评分完成后，绘图因本机Matplotlib样式名称不可用而失败；本最终封装只读取已锁定CSV和Gate JSON，未重新读取评分矩阵、未重新评分。\n""",encoding="utf-8")

    cols=["patient_id","n_cells","B0_NLL","R128_NEWTON_NLL","Delta_B0","B0_predicted_over_observed","R128_NEWTON_predicted_over_observed"]
    header="|"+"|".join(cols)+"|\n|"+"|".join(["---"]*len(cols))+"|\n"
    body="".join("|"+"|".join(str(row[c]) for c in cols)+"|\n" for _,row in pdf.iterrows())
    report=f"""# GSE242299 R128-Newton外部验证科学报告

最终状态：`{gate['decision']}`。

## 主要结论

- 8/8患者技术可评价，全部预注册患者和3,008个作者Tumor细胞均被保留。
- 患者等权平均Delta_B0为`{gate['mean_delta_B0']:.10g}`，中位数为`{gate['median_delta_B0']:.10g}`，两者均大于0。
- 仅`{gate['patients_improved_vs_B0']}/8`患者改善，未达到冻结的至少7/8门，因此总体判定为`FAIL_EXTERNAL_VALIDATION`。
- 实际改善患者为：{', '.join(pdf.loc[pdf.Delta_B0>0,'patient_id'])}；未改善患者为：{', '.join(pdf.loc[pdf.Delta_B0<=0,'patient_id'])}。
- 对实际5/8改善的单侧符号检验p值为`{gate['one_sided_sign_test_p']:.8g}`。

## 隔离与冻结完整性

- 预测SHA256：`{gate['prediction_sha256']}`；在评分前核验且评分后未改变。
- Predictor仅读取11,050个INFERENCE_GENES；Scorer在预测锁定后仅读取2,734个SCORE_GENES。
- checkpoint、SVD、训练集标准化、B0、beta及theta均未改变；theta=`{lock['theta']:.16g}`。
- 未因逐库RAW缺陷删除患者或细胞，未对外部数据重新拟合、校准、选择特征或调整参数。

## 患者级结果

{header}{body}
## 科学解释

R128在外部队列的平均和中位患者增益为正，但改善方向未跨足够多患者复现；因此不能声称达到预注册的来源独立泛化证据门。R128的预测总量整体高于B0，提示外部平台/队列上的校准偏移，是结果解释的重要组成部分。该阴性门结果不否定同队列留出验证，但限制了Paper 1对跨研究普适性的主张。

作者Tumor标签定义、平台差异以及GEO逐库RAW文件缺陷仍是限制；规范H5AD自身已通过raw-UMI完整性审计。按授权，本次验证完成后停止，不自动启动任何新模型开发或外部队列计算。
"""
    (RUN / "06_EXTERNAL_VALIDATION_REVIEW_ZH.md").write_text(report,encoding="utf-8")
    pd.DataFrame([{"stage":"locked_output_finalization_only","elapsed_seconds":time.time()-started,"python":sys.version.split()[0],"platform":platform.platform(),"score_matrix_read":False,"rescoring_performed":False}]).to_csv(RUN/"tables"/"RESOURCE_USAGE.csv",index=False,encoding="utf-8-sig")

    files=[]
    for path in sorted(p for p in RUN.rglob("*") if p.is_file() and p.name != "08_SHA256_MANIFEST.csv" and "__pycache__" not in p.parts):
        files.append({"relative_path":str(path.relative_to(RUN)),"bytes":path.stat().st_size,"sha256":sha256(path)})
    pd.DataFrame(files).to_csv(RUN/"08_SHA256_MANIFEST.csv",index=False,encoding="utf-8-sig")
    print(json.dumps({"status":gate["decision"],"manifest_files":len(files),"score_matrix_read":False,"rescoring_performed":False}))


if __name__ == "__main__":
    main()
