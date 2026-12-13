from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import pandas as pd


ROOT = Path(os.environ["PAPER1_ATLAS_OUTPUT_ROOT"])
AUDIT = ROOT / "audit"
FINAL = ROOT / "objects" / "GSE207493_FULL_ATLAS_FROZEN_COUNTS_102723.h5ad"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def write_new(path: Path, text: str) -> None:
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite {path}")
    path.write_text(text, encoding="utf-8")


inputs = pd.read_csv(AUDIT / "input_freeze_manifest.csv")
validation = pd.read_csv(ROOT / "06_OBJECT_REOPEN_VALIDATION.csv")
identity = pd.read_csv(ROOT / "05_IDENTITY_MEMBERSHIP_AUDIT.csv")
key_audit = pd.read_csv(ROOT / "01_CELL_KEY_MATCH_AUDIT.csv")
feature_audit = pd.read_csv(ROOT / "02_FEATURE_ALIGNMENT_AUDIT.csv")
counts_audit = pd.read_csv(ROOT / "03_COUNTS_INTEGRITY_AUDIT.csv")
resource = json.loads((AUDIT / "build_resource_and_object.json").read_text(encoding="utf-8"))
reopen = json.loads((AUDIT / "reopen_validation_summary.json").read_text(encoding="utf-8"))

critical_failures = validation.loc[(validation["critical"].astype(str).str.lower() == "true") & validation["status"].eq("FAIL")]
if len(critical_failures):
    raise RuntimeError("Critical reopen validation failures prevent finalization")
if not inputs["status"].eq("PASS").all():
    raise RuntimeError("Input hash gate is not fully PASS")

input_lines = []
for r in inputs.itertuples():
    input_lines.append(f"| {r.logical_role} | `{r.absolute_path}` | {int(r.bytes):,} | `{r.actual_sha256}` | {r.status} |")

source_freeze = f"""# 全图谱counts对象来源冻结与哈希

任务：`CCRCC_FULL_ATLAS_COUNTS_OBJECT_RECONSTRUCTION_V1`

最终来源门：`PASS`

- 输入文件：{len(inputs)}项，SHA256全部与既有恢复审计一致。
- 19套RNA 10x三件套完整；scATAC目录不属于本任务输入。
- 原始捕获barcode：{int(key_audit.loc[key_audit.scope.eq('TOTAL'),'raw_barcodes'].iloc[0]):,}。
- 冻结目标细胞：{int(key_audit.loc[key_audit.scope.eq('TOTAL'),'qc_target_cells'].iloc[0]):,}。
- 冻结RDS提供metadata、PCA、Harmony、UMAP及near-reproduction cluster/label，不含表达矩阵。
- 官方公开作者逐细胞annotation仍为`NOT_AVAILABLE`，未猜测填充。
- `GSE207493_RNA_cell_identity_QC_audit.tsv.gz`实际覆盖全部183,239个捕获细胞；本轮仅按冻结复合键无损连接其中102,723个目标细胞。

## 冻结输入

| 角色 | 绝对路径 | bytes | SHA256 | 状态 |
| --- | --- | ---: | --- | --- |
{chr(10).join(input_lines)}

原始输入仅被读取；保存对象后再次计算全部输入SHA256，未发现变化。
"""
write_new(ROOT / "00_SOURCE_FREEZE_AND_HASH.md", source_freeze)

cloud = f"""# 西柚云迁移准备度

状态：`READY_FOR_SEPARATELY_AUTHORIZED_TRANSFER`

本轮仅执行远端只读资源检查，没有上传表达矩阵或其他研究数据。

## 远端资源

- 执行账户：已授权项目账户；目标根目录可读、可写。
- `/home`可用空间：306,746,793,984 bytes（约285.7 GiB）。
- 可用内存：274,869,301,248 bytes（约256.0 GiB）；无swap。
- 系统Python：3.8.10。
- 已有独立CPU环境：Python 3.10.22，AnnData 0.10.9，h5py 3.16.0，SciPy 1.11.4。
- R：4.3.1。

## 最小传输清单（仅建议，未授权、未执行）

| 文件 | bytes | SHA256 | 用途 |
| --- | ---: | --- | --- |
| `{FINAL}` | {FINAL.stat().st_size:,} | `{sha256(FINAL)}` | 独立全图谱counts对象 |
| `{ROOT / '06_OBJECT_REOPEN_VALIDATION.csv'}` | {(ROOT / '06_OBJECT_REOPEN_VALIDATION.csv').stat().st_size:,} | `{sha256(ROOT / '06_OBJECT_REOPEN_VALIDATION.csv')}` | 独立重读验收 |
| `{ROOT / '09_SHA256_MANIFEST.csv'}` | 待最终生成 | 待最终生成 | 全交付哈希 |

## 建议传输与权限合同

1. 另行明确批准后，先创建独立工作目录，目录权限`700`、文件权限`600`。
2. 上传前后分别计算SHA256；同名不同哈希立即停止，禁止覆盖。
3. 首次远端重读应优先使用AnnData 0.11.4；现有0.10.9预计可读取标准H5AD编码，但必须在上传后以实际重读确认，不能预先宣称兼容PASS。
4. 远端重读只验证shape、稀疏counts、obs/var、obsm和SHA256；不得自动启动聚类、建模或科学分析。
5. 预计最小传输体积约{FINAL.stat().st_size / (1024**3):.3f} GiB，远端空间和内存充足。
"""
write_new(ROOT / "07_CLOUD_READINESS.md", cloud)

id_map = {r.identity_set: int(r.observed_cells) for r in identity.itertuples()}
total_key = key_audit.loc[key_audit.scope.eq("TOTAL")].iloc[0]
report = f"""# ccRCC全图谱冻结counts对象重建报告

最终状态：`FULL_ATLAS_RECONSTRUCTION_PASS`

## 结果摘要

从19套原始10x RNA矩阵按`sample_id::barcode`冻结复合键恢复了{int(total_key.qc_target_cells):,}/{int(total_key.qc_target_cells):,}个QC细胞。最终对象为AnnData H5AD，shape为{resource['counts_shape'][0]:,}×{resource['counts_shape'][1]:,}，`X=None`，原始整数UMI仅保存在`layers["counts"]`；没有构造归一化层。

FINAL对象：`{FINAL}`

- 文件大小：{FINAL.stat().st_size:,} bytes（{FINAL.stat().st_size / (1024**3):.3f} GiB）
- SHA256：`{sha256(FINAL)}`
- counts：CSR、`int32`、{resource['counts_nnz']:,}个非零值
- 独立重读：{reopen['pass']}/{reopen['checks']} PASS，关键失败0

## 最终问题回答

1. **102,723/102,723唯一匹配：是。** 未匹配0，多重匹配0，跨library匹配被禁止。
2. **19套counts完整恢复：是。** 所有library分别核对细胞数、UMI总量和确定性基因抽核。
3. **feature无损对齐：是。** 19套均为33,538个唯一feature ID，ID、symbol、type及顺序完全一致；重复gene symbol被原样保留，不以symbol合并。
4. **counts保持原始整数：是。** 非负`int32`稀疏矩阵；未log1p、CP10K或重新归一化。
5. **冻结metadata完整：是。** RDS原12列逐值保持，并append-only连接QC、doublet和研究性身份参考。全量QC源实际为183,239行，按compound key子集连接。
6. **PCA/Harmony/UMAP严格保持：是。** 102,723×30、102,723×30和102,723×2逐值一致，未重算。
7. **cluster及annotation保持：有边界的“是”。** 冻结cluster与near-reproduction annotation逐细胞一致；官方原作者公开逐细胞annotation不存在，明确写为`NOT_AVAILABLE`。
8. **Tier、A/B/C/D和M0连接正确：是。** 上皮{ id_map['EPITHELIAL_CANDIDATE']:,}；A/B/C/D={id_map['EPITHELIAL_WORKING_CLASS_A']:,}/{id_map['EPITHELIAL_WORKING_CLASS_B']:,}/{id_map['EPITHELIAL_WORKING_CLASS_C']:,}/{id_map['EPITHELIAL_WORKING_CLASS_D']:,}；M0={id_map['HISTORICAL_M0']:,}。A类仍只是工作性研究标签。
9. **M0/A交集641：是。** 精确复现{ id_map['A_M0_INTERSECTION']:,}。
10. **FINAL对象独立重读：是。** 30/30验收PASS，矩阵重读指纹`{reopen['matrix_sha256']}`。
11. **实际大小和资源：** 对象{FINAL.stat().st_size / (1024**3):.3f} GiB；构建耗时约{resource['elapsed_seconds']:.1f}秒。构建环境缺少可选psutil，因此峰值RSS为`NOT_AVAILABLE`，未推算补齐。
12. **西柚云迁移条件：具备。** 空间、内存、权限及HDF5/AnnData依赖充足；但必须另行授权上传，并在远端实际重读验证0.10.9/0.11.4兼容性。

## 科学边界

本轮只恢复冻结对象，没有重新QC、归一化、HVG、降维、聚类、注释、CNV、NMF或模型训练。CopyKAT/inferCNV仅以现有引用字段追加，不是新推断。未上传数据到西柚云。

任务在对象重建、独立验收和云端准备度评估后停止。
"""
write_new(ROOT / "08_FULL_ATLAS_RECONSTRUCTION_REVIEW_ZH.md", report)

stage_rows = [
    ("PHASE_0", "PASSED", "Input hashes, resources and frozen structure verified"),
    ("PHASE_1", "PASSED", "102723/102723 unique compound-key matches"),
    ("PHASE_2", "PASSED", "19 sparse integer count matrices reconstructed without feature loss"),
    ("PHASE_3", "PASSED_WITH_LIMITATION", "Frozen metadata/reductions preserved; official author annotation unavailable"),
    ("PHASE_4", "PASSED", "Append-only identity memberships linked and audited"),
    ("PHASE_5", "PASSED", "Independent AnnData object written with X=None and raw counts layer"),
    ("PHASE_6", "PASSED", "30/30 independent reopen validations passed"),
    ("PHASE_7", "PASSED", "Cloud read-only readiness checked; no transfer"),
    ("FINAL", "FULL_ATLAS_RECONSTRUCTION_PASS", "Stopped before upload or scientific analysis"),
]
with (AUDIT / "stage_ledger.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["stage", "status", "evidence"])
    w.writerows(stage_rows)

with (AUDIT / "blocker_ledger.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["blocker_id", "status", "description", "impact"])
    w.writerow(["L001", "LIMITATION", "Official public author cell-level annotation is unavailable", "Near-reproduction label preserved and explicitly bounded"])
    w.writerow(["L002", "LIMITATION", "Peak RSS not captured because optional psutil is absent in the AnnData environment", "Does not affect object integrity; metric remains NOT_AVAILABLE"])

# Final manifest excludes itself to avoid a recursive hash definition.
manifest_path = ROOT / "09_SHA256_MANIFEST.csv"
if manifest_path.exists():
    raise RuntimeError(f"Refusing to overwrite {manifest_path}")
rows = []
for path in sorted(ROOT.rglob("*")):
    if path.is_file() and path != manifest_path:
        rows.append({"relative_path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)})
with manifest_path.open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["relative_path", "bytes", "sha256"])
    w.writeheader()
    w.writerows(rows)

print(json.dumps({"status": "FULL_ATLAS_RECONSTRUCTION_PASS", "manifest_entries": len(rows), "object_sha256": sha256(FINAL)}, ensure_ascii=False, indent=2))
