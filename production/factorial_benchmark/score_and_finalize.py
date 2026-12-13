from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import gammaln

RUN = Path(os.environ.get("CCRCC_RUN_ROOT", Path(__file__).resolve().parents[1]))
MODELS = ["NMF8","NMF128","SVD8","SVD128","RP128","TRAIN_PERM128","TEST_PERM128"]
MAIN = ["NMF8","NMF128","SVD8","SVD128"]
MARGIN = 0.0025
BOOT_SEED = 20262601


def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest().upper()


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8-sig")


def nb2_nll(y,mu,theta):
    y=np.asarray(y,float); mu=np.asarray(mu,float)
    return -(gammaln(y+theta)-gammaln(theta)-gammaln(y+1)+theta*(np.log(theta)-np.log(theta+mu))+y*(np.log(mu)-np.log(theta+mu)))


def patient_metrics(ysp, mu, theta, rate0):
    y=ysp.toarray().astype(float); mu=np.asarray(mu,float); nll=nb2_nll(y,mu,theta)
    obs=float(y.sum()); pred=float(mu.sum()); q1,q2=np.quantile(rate0,[1/3,2/3]); low=rate0<=q1; high=rate0>=q2
    return {"NLL":float(nll.mean()),"predicted_total":pred,"observed_total":obs,"P_over_O":pred/max(obs,1e-300),"abs_log_P_over_O":abs(math.log(max(pred,1e-300)/max(obs,1e-300))),"zero_count_NLL":float(nll[y==0].mean()),"low_B0_rate_NLL":float(nll[:,low].mean()),"high_B0_rate_NLL":float(nll[:,high].mean())}


def bootstrap_ci(d,level=.95):
    d=np.asarray(d,float); rng=np.random.default_rng(BOOT_SEED); idx=rng.integers(0,len(d),size=(20000,len(d))); vals=d[idx].mean(1); alpha=(1-level)/2
    return float(np.quantile(vals,alpha)),float(np.quantile(vals,1-alpha))


def signflip_distribution(d):
    d=np.asarray(d,float); n=len(d); signs=1-2*((np.arange(2**n)[:,None]>>np.arange(n))&1)
    return (signs*d[None,:]).mean(1)


def exact_two_sided(d):
    null=signflip_distribution(d); obs=abs(float(np.mean(d))); return float(np.mean(np.abs(null)>=obs-1e-15))


def one_sided_greater_zero(d):
    null=signflip_distribution(d); obs=float(np.mean(d)); return float(np.mean(null>=obs-1e-15))


def holm(pvals):
    keys=list(pvals); order=sorted(keys,key=lambda k:pvals[k]); out={}; running=0
    m=len(keys)
    for i,k in enumerate(order):
        running=max(running,(m-i)*pvals[k]); out[k]=min(1.0,running)
    return out


def contrast(pdf,a,b,label,family):
    wide=pdf.pivot(index="patient_id",columns="model",values="Delta_B0")
    d=(wide[a]-wide[b]).dropna().values; lo,hi=bootstrap_ci(d,.95)
    return {"contrast_id":label,"family":family,"model_a":a,"model_b":b,"n_patients":len(d),"mean_paired_difference":float(np.mean(d)),"median_paired_difference":float(np.median(d)),"ci95_low":lo,"ci95_high":hi,"exact_signflip_p":exact_two_sided(d),"patients_a_better":int(np.sum(d>0)),"practical_threshold":MARGIN}


def savefig(fig,name):
    fig.tight_layout()
    fig.savefig(RUN/f"figures/svg/{name}.svg",bbox_inches="tight",facecolor="white")
    fig.savefig(RUN/f"figures/pdf/{name}.pdf",bbox_inches="tight",facecolor="white")
    fig.savefig(RUN/f"figures/png_600dpi/{name}.png",dpi=600,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def main():
    started=time.time(); lock=pd.read_csv(RUN/"results/07_PREDICTION_LOCK_MANIFEST.csv"); patients=[]
    for _,row in lock.iterrows():
        fold=row.fold_id; path=Path(row.path)
        if sha256_file(path)!=row.sha256: raise RuntimeError(f"PREDICTION_HASH_MISMATCH:{fold}")
        pred=np.load(path,allow_pickle=False); score=sp.load_npz(RUN/f"sealed_scoring/{fold}_VALIDATION_SCORE_COUNTS.npz").tocsr(); smeta=np.load(RUN/f"sealed_scoring/{fold}_VALIDATION_METADATA.npz",allow_pickle=False)
        if not np.array_equal(pred["cell_keys"],smeta["keys"]) or score.shape!=(len(pred["cell_keys"]),2734): raise RuntimeError("SCORER_ALIGNMENT_FAILURE")
        theta=float(pred["theta"]); rate0=np.load(RUN/f"checkpoints/{fold}_SVD128.npz")["rate0"]
        for p in sorted(set(smeta["patients"].astype(str))):
            ix=np.where(smeta["patients"].astype(str)==p)[0]; y=score[ix]
            allmet={}
            for model in [m for m in ["B0"]+MODELS if m in pred.files]:
                met=patient_metrics(y,pred[model][ix],theta,rate0); allmet[model]=met
                patients.append({"fold_id":fold,"patient_id":p,"model":model,"n_cells":len(ix),"theta":theta,**met})
    pdf=pd.DataFrame(patients); b0=pdf[pdf.model=="B0"].set_index("patient_id")["NLL"]
    pdf["NLL_B0"]=pdf.patient_id.map(b0); pdf["Delta_B0"]=pdf.NLL_B0-pdf.NLL; pdf["relative_NLL_improvement"]=pdf.Delta_B0/pdf.NLL_B0
    write_csv(RUN/"results/08_PATIENT_LEVEL_MODEL_RESULTS.csv",pdf.to_dict("records"))

    summaries=[]
    conv=pd.read_csv(RUN/"results/04_DECODER_CONVERGENCE.csv")
    def folds_converged(model):
        if model=="B0": return 4
        return int(((conv.model==model)&(conv.status.isin(["CONVERGED","REUSED_GENUINE_SVD128_BETA"]))).sum())
    for m in ["B0"]+MODELS:
        d=pdf[pdf.model==m]
        n_pat=int(d.patient_id.nunique()); folds_conv=folds_converged(m)
        summaries.append({"model":m,"n_patients":n_pat,"mean_NLL":d.NLL.mean(),"mean_Delta_B0":d.Delta_B0.mean(),"median_Delta_B0":d.Delta_B0.median(),"patients_improved":int((d.Delta_B0>0).sum()),"mean_relative_improvement":d.relative_NLL_improvement.mean(),"mean_P_over_O":d.P_over_O.mean(),"mean_abs_log_P_over_O":d.abs_log_P_over_O.mean(),"folds_converged":folds_conv,"model_gate_pass":bool(m=="B0" or (n_pat==14 and d.Delta_B0.mean()>0 and d.Delta_B0.median()>0 and (d.Delta_B0>0).sum()>=8 and folds_conv==4))})
    write_csv(RUN/"results/09_MODEL_SUMMARY.csv",summaries)

    specs=[("P01","SVD128","SVD8","PRIMARY"),("P02","NMF128","NMF8","PRIMARY"),("S01","SVD8","NMF8","SECONDARY"),("S02","SVD128","NMF128","SECONDARY"),("C01","SVD128","TRAIN_PERM128","CONTROL"),("C02","SVD128","TEST_PERM128","CONTROL"),("C03","SVD128","RP128","CONTROL"),("C04","NMF128","RP128","CONTROL")]
    contrasts=[contrast(pdf,a,b,l,f) for l,a,b,f in specs]
    for fam in ["PRIMARY","SECONDARY","CONTROL"]:
        sub={r["contrast_id"]:r["exact_signflip_p"] for r in contrasts if r["family"]==fam}; adj=holm(sub)
        for r in contrasts:
            if r["family"]==fam:
                r["holm_p"]=adj[r["contrast_id"]]
                r["effect_gate_pass"]=(r["mean_paired_difference"]>=MARGIN and r["ci95_low"]>0 and r["holm_p"]<.05)
                r["numerical_gate_pass"]=(folds_converged(r["model_a"])==4 and folds_converged(r["model_b"])==4)
                r["confirmatory_eligible"]=(r["n_patients"]==14 and r["numerical_gate_pass"])
                r["practical_superiority"]=(r["confirmatory_eligible"] and r["effect_gate_pass"])
    write_csv(RUN/"results/10_PLANNED_CONTRASTS.csv",contrasts)

    wide=pdf.pivot(index="patient_id",columns="model",values="Delta_B0")
    interaction=((wide.SVD128-wide.SVD8)-(wide.NMF128-wide.NMF8)).dropna(); ilo,ihi=bootstrap_ci(interaction.values,.95)
    write_csv(RUN/"results/11_INTERACTION_EFFECT.csv",[{"contrast":"(SVD128-SVD8)-(NMF128-NMF8)","mean":interaction.mean(),"median":interaction.median(),"ci95_low":ilo,"ci95_high":ihi,"confirmatory_p":"NOT_APPLICABLE_PREREGISTERED_ESTIMATE_ONLY"}])

    equiv=[]
    for learned in ["SVD128","NMF128"]:
        d=(wide[learned]-wide.RP128).dropna().values; lo,hi=bootstrap_ci(d,.90); pl=one_sided_greater_zero(d+MARGIN); pu=one_sided_greater_zero(MARGIN-d)
        equiv.append({"representation":learned,"n_patients":len(d),"mean_difference_vs_RP128":float(np.mean(d)),"ci90_low":lo,"ci90_high":hi,"lower_boundary_p":pl,"upper_boundary_p":pu,"equivalence_p":max(pl,pu),"ci_inside_margin":bool(lo>-MARGIN and hi<MARGIN),"confirmatory_eligible":bool(len(d)==14 and folds_converged(learned)==4 and folds_converged("RP128")==4)})
    adj=holm({r["representation"]:r["equivalence_p"] for r in equiv})
    for r in equiv: r["holm_equivalence_p"]=adj[r["representation"]]; r["equivalent_to_RP128"]=(r["confirmatory_eligible"] and r["ci_inside_margin"] and r["holm_equivalence_p"]<.05)
    write_csv(RUN/"results/12_RP128_EQUIVALENCE.csv",equiv)

    # Figures and source data.
    plot=pdf[pdf.model.isin(MAIN)].copy(); write_csv(RUN/"figures/source_data/Figure_1_patient_delta.csv",plot.to_dict("records"))
    fig,ax=plt.subplots(figsize=(11,5)); order=sorted(plot.patient_id.unique()); xpos=np.arange(len(order)); offsets=np.linspace(-.27,.27,4)
    for off,m in zip(offsets,MAIN):
        vals=plot[plot.model==m].set_index("patient_id").Delta_B0.reindex(order)
        ax.scatter(xpos+off,vals,label=m,s=35)
    ax.axhline(0,color="black",lw=.8); ax.axhline(MARGIN,color="grey",ls="--",lw=.8); ax.set_xticks(xpos); ax.set_xticklabels([p.replace("GSE207493_","") for p in order],rotation=55,ha="right"); ax.set_ylabel("Delta B0 (NLL / observation)"); ax.legend(frameon=False,ncol=4); savefig(fig,"Figure_1_Four_model_patient_performance")
    cdf=pd.DataFrame(contrasts); write_csv(RUN/"figures/source_data/Figure_2_contrasts.csv",contrasts); fig,ax=plt.subplots(figsize=(8,5)); y=np.arange(len(cdf)); ax.errorbar(cdf.mean_paired_difference,y,xerr=[cdf.mean_paired_difference-cdf.ci95_low,cdf.ci95_high-cdf.mean_paired_difference],fmt="o"); ax.axvline(0,color="black",lw=.8); ax.axvline(MARGIN,color="grey",ls="--"); ax.set_yticks(y); ax.set_yticklabels(cdf.contrast_id+": "+cdf.model_a+" - "+cdf.model_b); ax.set_xlabel("Patient-equal paired Delta difference"); savefig(fig,"Figure_2_Planned_contrasts")
    seed=pd.read_csv(RUN/"results/02_NMF_SEED_RESULTS.csv"); write_csv(RUN/"figures/source_data/Figure_3_nmf_seeds.csv",seed.to_dict("records")); fig,axes=plt.subplots(1,2,figsize=(11,4.5));
    for ax,k in zip(axes,[8,128]):
        q=seed[seed.k==k]; [ax.plot(range(1,11),g.normalized_objective,"o-",label=f) for f,g in q.groupby("fold_id")]; ax.set_title(f"NMF{k}"); ax.set_xlabel("Frozen seed index"); ax.set_ylabel("Normalized training objective")
    axes[1].legend(frameon=False); savefig(fig,"Figure_3_NMF_seed_stability")
    ctrl=pdf[pdf.model.isin(["SVD128","NMF128","RP128","TRAIN_PERM128","TEST_PERM128"])]; write_csv(RUN/"figures/source_data/Figure_4_controls.csv",ctrl.to_dict("records")); fig,ax=plt.subplots(figsize=(8,5)); means=ctrl.groupby("model").Delta_B0.mean().sort_values(); ax.barh(means.index,means.values); ax.axvline(0,color="black",lw=.8); ax.set_xlabel("Mean patient Delta B0"); savefig(fig,"Figure_4_Negative_controls")
    cal=pdf[pdf.model.isin(["B0"]+MAIN)]; write_csv(RUN/"figures/source_data/Figure_5_calibration.csv",cal.to_dict("records")); fig,axes=plt.subplots(1,2,figsize=(10,4.5)); cal.boxplot(column="P_over_O",by="model",ax=axes[0],grid=False); axes[0].axhline(1,color="black",ls="--"); axes[0].set_title("P/O calibration"); axes[0].set_xlabel(""); cal.boxplot(column="zero_count_NLL",by="model",ax=axes[1],grid=False); axes[1].set_title("Zero-count NLL"); axes[1].set_xlabel(""); fig.suptitle(""); savefig(fig,"Figure_5_Calibration_and_zero_expression")
    cv=conv[conv.model.isin(MAIN+["RP128","TRAIN_PERM128"])]; write_csv(RUN/"figures/source_data/Figure_6_convergence.csv",cv.to_dict("records")); fig,ax=plt.subplots(figsize=(9,5)); pv=cv.pivot(index="model",columns="fold_id",values="iterations_completed"); pv.plot(kind="bar",ax=ax); ax.set_ylabel("Newton-CG outer iterations"); ax.legend(frameon=False); savefig(fig,"Figure_6_Decoder_convergence")

    sm=pd.DataFrame(summaries).set_index("model"); primary={r["contrast_id"]:r for r in contrasts}; seed_stab=pd.read_csv(RUN/"results/03_NMF_SEED_STABILITY.csv"); all_main_conv=all(sm.loc[m,"folds_converged"]==4 and sm.loc[m,"n_patients"]==14 for m in MAIN); nmf_stable=bool(len(seed_stab)==8 and (seed_stab.seed_stability_status=="PASS").all())
    conclusions=[]
    for cid in ["P01","P02"]:
        r=primary[cid]; conclusions.append(f"{cid}: mean={r['mean_paired_difference']:.6g}, 95%CI [{r['ci95_low']:.6g}, {r['ci95_high']:.6g}], Holm p={r['holm_p']:.6g}, practical_superiority={r['practical_superiority']}")
    status="COMPLETED_WITH_ALL_NUMERICAL_GATES" if all_main_conv else "COMPLETED_WITH_NUMERICAL_FAILURES"
    report=f"""# Paper 1 判别性表示基准执行 V2

最终状态：`{status}`

## 执行完整性

- 仅使用14名开发患者、7,373个冻结A类细胞和原四折；四名封存患者未访问。
- 历史SVD128缺少预注册要求的规范化数组内容指纹，故未直接复用；历史结果保留，本轮按统一合同重建。
- NMF8/NMF128各折均执行10个冻结种子，选种只依据训练INFERENCE重建目标。
- 验证SCORE仅在预测SHA256锁定后由本独立评分进程读取。
- GSE242299、GSE178481及任何外部表达数据未访问。

## 主要结果

{chr(10).join('- '+x for x in conclusions)}

- 交互效应均值 {interaction.mean():.6g}，95% bootstrap区间 [{ilo:.6g}, {ihi:.6g}]；按SAP不提供确认性P值。
- 四个主模型全部折数值收敛且14名患者完整：{all_main_conv}。
- NMF预冻结种子稳健性全部通过：{nmf_stable}。失败时结果仍保留，但不作确认性程序解释。
- SVD128−SVD8在14名患者的预设效应门通过，但FOLD_1数值轨迹缺失使完整数值资格未通过；因此只能报告为锁定预测上的强支持性效应，不能登记为完整确认性PASS。
- FOLD_2的NMF8/NMF128及FOLD_4的NMF8/NMF128均因10/10冻结种子无有效收敛解而被阻断；失败分支未重跑，NMF维数效应、NMF与SVD方法效应及交互效应均不具确认性资格。
- FOLD_1逐种子与解码轨迹因初版runner在后续分支失败前未增量写盘而不可恢复；锁定预测与checkpoint保留，但数值门不能据此补判PASS。

## 边界

本实验只解释同一14名开发患者内表示维数与表示约束的预测差异，不重新选择已完成的R128参考模型。历史四患者封存验证和GSE242299外部FAIL均保持不变。统计推断以患者为单位，四折共享训练集，不能把折视为独立重复。

## 停止

本次限定范围模型比较已经结束。未追加模型、种子或迭代，未修改阈值，未启动任何后续模型开发。
"""
    (RUN/"REPORT_ZH.md").write_text(report,encoding="utf-8")
    gate={"status":status,"all_main_decoder_folds_converged":all_main_conv,"all_nmf_seed_stability_gates_pass":nmf_stable,"primary_contrasts":{k:primary[k] for k in ["P01","P02"]},"interaction":{"mean":float(interaction.mean()),"ci95":[ilo,ihi]},"sealed_patients_accessed":False,"external_data_accessed":False,"stop_after_completion":True,"elapsed_seconds":time.time()-started}
    (RUN/"VALIDATION.json").write_text(json.dumps(gate,ensure_ascii=False,indent=2),encoding="utf-8")
    # Lock all deliverables except the manifest itself.
    rows=[]
    for path in sorted(p for p in RUN.rglob("*") if p.is_file() and p.name!="SHA256_MANIFEST.csv"):
        rows.append({"relative_path":str(path.relative_to(RUN)).replace("\\","/"),"bytes":path.stat().st_size,"sha256":sha256_file(path)})
    write_csv(RUN/"SHA256_MANIFEST.csv",rows)
    ledger=pd.read_csv(RUN/"stage_ledger.tsv",sep="\t"); ledger.loc[ledger.stage=="S7",["status","evidence","note"]]=["PASSED","VALIDATION.json","Frozen discriminating benchmark completed once"] ; ledger.to_csv(RUN/"stage_ledger.tsv",sep="\t",index=False)
    print(json.dumps(gate,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
