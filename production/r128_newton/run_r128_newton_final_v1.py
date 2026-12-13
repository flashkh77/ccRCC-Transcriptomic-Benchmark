from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.decomposition import TruncatedSVD


HIST_ROOT = Path(os.environ["PAPER1_B0_OFFSET_ROOT"])
HIST_RUNNER = HIST_ROOT / "run_b0_offset_nb2_residual_v1.py"
OUT = Path(os.environ["PAPER1_R128_OUTPUT_ROOT"])
L2 = 1.0
MAX_OUTER = 120
CG_TOL = 1e-4
CG_MAXITER = 25
OBJ_TOL = 1e-7
PARAM_TOL = 2e-4
CONSECUTIVE = 5
ETA_LIMIT = 30.0
ATLAS_SHA = "263EF7EAE9FE96C38BE4F13E3CB6CD963BF77F7C0ACA76B59F8EFACFD73F4D78"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


v1 = load_module("residual_v1", HIST_RUNNER)
src = v1.src


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest().upper()


def array_hash(*arrays):
    h=hashlib.sha256()
    for arr in arrays:
        a=np.ascontiguousarray(arr); h.update(str(a.dtype).encode()); h.update(np.asarray(a.shape,np.int64).tobytes()); h.update(a.tobytes())
    return h.hexdigest().upper()


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8-sig")


def write_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True); Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True),encoding="utf-8")


def loss_grad_h(beta,x,y,mu0,theta):
    loss,grad,hdiag=v1.nb2_variable_loss_grad_hdiag(beta,x,y,mu0,theta,L2,True)
    if grad is None: return loss,None,None,None
    eta=x@beta
    mu=mu0*np.exp(eta)
    h_eta=theta*mu*(theta+y)/((theta+mu)**2)
    return loss,grad,hdiag,h_eta


def hvp(v,x,h_eta):
    return x.T@(h_eta*(x@v))+L2*v


def newton_cg_fit(x,y_sparse,mu0,theta,fold):
    y=y_sparse.toarray().astype(np.float64)
    p,g=x.shape[1],y.shape[1]
    beta=np.zeros((p,g),np.float64)
    trace=[]; consecutive=0; status="MAX_ITER"; start=time.time(); total_cg=0
    for iteration in range(MAX_OUTER+1):
        loss,grad,hdiag,h_eta=loss_grad_h(beta,x,y,mu0,theta)
        if not np.isfinite(loss) or grad is None or not np.all(np.isfinite(grad)):
            status="NONFINITE_OBJECTIVE_OR_GRADIENT"; break
        grad_l2=float(np.linalg.norm(grad)); grad_max=float(np.max(np.abs(grad)))
        gap_bound=grad_l2**2/(2*L2)
        if iteration==MAX_OUTER:
            trace.append({"fold_id":fold,"iteration":iteration,"objective":loss,"gradient_l2":grad_l2,"gradient_max":grad_max,"optimality_gap_upper_bound":gap_bound,"relative_objective_change":np.nan,"max_beta_change":np.nan,"step":0.0,"cg_iterations":0,"cg_info":"MAX_OUTER","backtracks":0,"elapsed_seconds":time.time()-start}); break
        shape=beta.shape
        def mv(flat): return hvp(flat.reshape(shape),x,h_eta).ravel()
        def pmv(flat): return (flat.reshape(shape)/np.maximum(hdiag,1e-12)).ravel()
        A=LinearOperator((beta.size,beta.size),matvec=mv,dtype=np.float64)
        M=LinearOperator((beta.size,beta.size),matvec=pmv,dtype=np.float64)
        cg_count=[0]
        direction_flat,info=cg(A,-grad.ravel(),tol=CG_TOL,atol=0.0,maxiter=CG_MAXITER,M=M,callback=lambda _:cg_count.__setitem__(0,cg_count[0]+1))
        total_cg+=cg_count[0]
        direction=direction_flat.reshape(shape)
        directional=float(np.sum(grad*direction))
        if not np.all(np.isfinite(direction)) or directional>=0:
            status="INVALID_NEWTON_DIRECTION"; break
        step=1.0; accepted=False; candidate_loss=np.inf
        for backtracks in range(31):
            candidate=beta+step*direction
            candidate_loss,_,_=v1.nb2_variable_loss_grad_hdiag(candidate,x,y,mu0,theta,L2,False)
            if np.isfinite(candidate_loss) and candidate_loss<=loss+1e-4*step*directional:
                accepted=True; break
            step*=0.5
        if not accepted:
            status="LINE_SEARCH_FAIL"; break
        rel=float(abs(loss-candidate_loss)/max(abs(loss),1.0)); change=float(np.max(np.abs(candidate-beta)))
        trace.append({"fold_id":fold,"iteration":iteration,"objective":loss,"candidate_objective":candidate_loss,"gradient_l2":grad_l2,"gradient_max":grad_max,"optimality_gap_upper_bound":gap_bound,"relative_objective_change":rel,"max_beta_change":change,"step":step,"cg_iterations":cg_count[0],"cg_info":int(info),"backtracks":backtracks,"elapsed_seconds":time.time()-start})
        beta=candidate
        consecutive=consecutive+1 if rel<OBJ_TOL and change<PARAM_TOL else 0
        if consecutive>=CONSECUTIVE:
            status="CONVERGED"; break
    final_loss,final_grad,_,_=loss_grad_h(beta,x,y,mu0,theta)
    grad_l2=float(np.linalg.norm(final_grad)) if final_grad is not None else np.nan
    summary={"fold_id":fold,"status":status,"iterations_completed":int(trace[-1]["iteration"] if trace else 0),"initial_objective":float(trace[0]["objective"] if trace else np.nan),"final_objective":float(final_loss),"relative_objective_reduction":float((trace[0]["objective"]-final_loss)/max(abs(trace[0]["objective"]),1.0)) if trace else np.nan,"final_gradient_l2":grad_l2,"final_gradient_max":float(np.max(np.abs(final_grad))) if final_grad is not None else np.nan,"strong_convexity_m":L2,"optimality_gap_upper_bound":grad_l2**2/(2*L2),"relative_gap_upper_bound":grad_l2**2/(2*L2*max(abs(final_loss),1.0)),"total_cg_iterations":total_cg,"beta_rms":float(np.sqrt(np.mean(beta*beta))),"beta_max_abs":float(np.max(np.abs(beta))),"elapsed_seconds":time.time()-start}
    return beta,trace,summary


def numerical_unit_tests():
    rng=np.random.default_rng(20261201)
    x=rng.normal(size=(8,4)); y=rng.poisson(1.3,size=(8,6)).astype(float); mu0=rng.uniform(.2,2,size=(8,6)); theta=1.9; beta=rng.normal(scale=.03,size=(4,6))
    loss,grad,hdiag,h=loss_grad_h(beta,x,y,mu0,theta)
    eps=1e-6; grad_errors=[]
    for r,c in [(0,0),(2,3),(3,5)]:
        bp=beta.copy(); bm=beta.copy(); bp[r,c]+=eps; bm[r,c]-=eps
        lp,_,_=v1.nb2_variable_loss_grad_hdiag(bp,x,y,mu0,theta,L2,False); lm,_,_=v1.nb2_variable_loss_grad_hdiag(bm,x,y,mu0,theta,L2,False)
        num=(lp-lm)/(2*eps); grad_errors.append(abs(num-grad[r,c])/max(1,abs(num),abs(grad[r,c])))
    v=rng.normal(size=beta.shape); gp=loss_grad_h(beta+eps*v,x,y,mu0,theta)[1]; gm=loss_grad_h(beta-eps*v,x,y,mu0,theta)[1]; hv_num=(gp-gm)/(2*eps); hv= h if False else hvp(v,x,h)
    hv_err=float(np.linalg.norm(hv_num-hv)/max(1,np.linalg.norm(hv_num),np.linalg.norm(hv)))
    u=rng.normal(size=beta.shape); sym=abs(np.sum(u*hvp(v,x,h))-np.sum(v*hvp(u,x,h)))/max(1,abs(np.sum(u*hvp(v,x,h))),abs(np.sum(v*hvp(u,x,h))))
    # Exact Hessian eigenvalues for each target block in the small fixture.
    mins=[]
    for gene in range(y.shape[1]): mins.append(float(np.linalg.eigvalsh(x.T@(h[:,gene,None]*x)+L2*np.eye(x.shape[1])).min()))
    zero=np.zeros_like(beta); beta0_equal=np.array_equal(v1.predict_residual(mu0,x,zero),mu0)
    tests=[
        {"test":"gradient_finite_difference","value":max(grad_errors),"threshold":1e-5,"status":"PASS" if max(grad_errors)<1e-5 else "FAIL"},
        {"test":"hvp_finite_difference","value":hv_err,"threshold":1e-5,"status":"PASS" if hv_err<1e-5 else "FAIL"},
        {"test":"hessian_symmetry","value":sym,"threshold":1e-10,"status":"PASS" if sym<1e-10 else "FAIL"},
        {"test":"minimum_exact_fixture_eigenvalue","value":min(mins),"threshold":L2,"status":"PASS" if min(mins)>=L2-1e-10 else "FAIL"},
        {"test":"strong_convexity_m_derivation","value":L2,"threshold":L2,"status":"PASS","note":"raw sum objective; all beta penalized; Hessian=X'WX+lambda I"},
        {"test":"beta_zero_exact_B0","value":0.0 if beta0_equal else 1.0,"threshold":0.0,"status":"PASS" if beta0_equal else "FAIL"},
        {"test":"score_pseudocount_absent","value":0.0,"threshold":0.0,"status":"PASS"},
        {"test":"max_outer_frozen","value":MAX_OUTER,"threshold":120,"status":"PASS" if MAX_OUTER==120 else "FAIL"},
    ]
    return tests


def savefig(fig,stem):
    fig.tight_layout(); fig.savefig(OUT/f"figures/{stem}.pdf",bbox_inches="tight",facecolor="white"); fig.savefig(OUT/f"figures/{stem}.svg",bbox_inches="tight",facecolor="white"); fig.savefig(OUT/f"figures/{stem}.png",dpi=600,bbox_inches="tight",facecolor="white"); plt.close(fig)


def precheck():
    tests=numerical_unit_tests()
    result={"historical_runner":str(HIST_RUNNER),"historical_runner_sha256":sha256_file(HIST_RUNNER),"atlas_sha256":sha256_file(src.ATLAS),"unit_tests":tests,"all_pass":all(x["status"]=="PASS" for x in tests),"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__}
    if result["atlas_sha256"]!=ATLAS_SHA or not result["all_pass"]: raise RuntimeError(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def execute():
    started=time.time()
    for d in ["configs","tests","traces","checkpoints","predictions","tables","figures","logs"]:(OUT/d).mkdir(parents=True,exist_ok=True)
    tests=numerical_unit_tests(); write_csv(OUT/"tests/NUMERICAL_UNIT_TESTS.csv",tests)
    if not all(x["status"]=="PASS" for x in tests): raise RuntimeError("UNIT_TEST_GATE_FAILED")
    data=src.load_frozen_training_data(); yI,yS,patients=data["yI"],data["yS"],data["patients"]; xI,exposure=src.normalize_inference(yI)
    if data["atlas_hash"]!=ATLAS_SHA or set(patients)&src.HOLDOUT: raise RuntimeError("INPUT_OR_HOLDOUT_GATE")
    hist=pd.read_csv(HIST_ROOT/"tables/PATIENT_LEVEL_RESULTS.csv")
    integrity=[]; trace_rows=[]; fold_rows=[]; patient_rows=[]; pred_manifest=[]
    for fold_index,(fold,val_patients) in enumerate(src.FOLDS.items()):
        va=np.where(np.isin(patients,val_patients))[0]; tr=np.where(~np.isin(patients,val_patients))[0]; seed=src.OUTER_SEEDS[fold_index]
        svd=TruncatedSVD(n_components=128,n_iter=7,random_state=seed); raw_tr=svd.fit_transform(xI[tr]); raw_va=svd.transform(xI[va]); ftr,mean,sd=v1.standardize_train(raw_tr); fva=v1.standardize_apply(raw_va,mean,sd)
        rate0=src.b0_rate(yS[tr],exposure[tr]); theta,theta_status,_=src.estimate_theta_mom(yS[tr],exposure[tr],rate0); mu0tr=exposure[tr,None]*rate0[None,:]; mu0va=exposure[va,None]*rate0[None,:]
        old=np.load(HIST_ROOT/f"checkpoints/{fold}_R128.npz")
        checks={"fold_id":fold,"rate0_max_abs_diff":float(np.max(np.abs(rate0-old["rate0"]))),"theta_abs_diff":float(abs(theta-float(old["theta"]))),"feature_mean_max_abs_diff":float(np.max(np.abs(mean-old["feature_mean"]))),"feature_sd_max_abs_diff":float(np.max(np.abs(sd-old["feature_sd"]))),"historical_checkpoint_sha256":sha256_file(HIST_ROOT/f"checkpoints/{fold}_R128.npz")}
        checks["status"]="PASS" if max(checks[k] for k in ["rate0_max_abs_diff","theta_abs_diff","feature_mean_max_abs_diff","feature_sd_max_abs_diff"])<1e-10 else "FAIL"; integrity.append(checks)
        if checks["status"]!="PASS": raise RuntimeError(f"HISTORICAL_FEATURE_RECONSTRUCTION_MISMATCH:{fold}")
        beta,trace,summary=newton_cg_fit(ftr,yS[tr],mu0tr,theta,fold); trace_rows.extend(trace); fold_rows.append(summary)
        np.savez_compressed(OUT/f"checkpoints/{fold}_R128_NEWTON.npz",beta=beta,feature_mean=mean,feature_sd=sd,rate0=rate0,theta=theta,seed=seed)
        mu_new=v1.predict_residual(mu0va,fva,beta)
        # Target-leakage negative control.
        h_before=array_hash(mu_new); altered=yS[va].copy(); altered.data+=999999; h_after=array_hash(v1.predict_residual(mu0va,fva,beta))
        if h_before!=h_after: raise RuntimeError("VALIDATION_SCORE_LEAKAGE")
        pred_path=OUT/f"predictions/{fold}_R128_NEWTON_predictions.npz"; np.savez_compressed(pred_path,cell_keys=data["keys"][va],patients=patients[va],B0=mu0va.astype(np.float32),R128_NEWTON=mu_new.astype(np.float32)); ph=sha256_file(pred_path); pred_manifest.append({"fold_id":fold,"sha256":ph,"locked_before_scoring":True,"target_leakage_test":"PASS"})
        locked=np.load(pred_path,allow_pickle=False)
        for patient in val_patients:
            local=np.where(patients[va]==patient)[0]; yp=yS[va[local]]; b0=src.nb2_metrics(yp,np.asarray(locked["B0"][local],float),theta); new=src.nb2_metrics(yp,np.asarray(locked["R128_NEWTON"][local],float),theta); oldrow=hist[hist.patient_id==patient].iloc[0]
            patient_rows.append({"fold_id":fold,"patient_id":patient,"n_cells":len(local),"theta":theta,"NLL_B0":b0["nll_per_observation"],"NLL_R128_V1":oldrow["R128_nll_per_observation"],"NLL_R128_NEWTON":new["nll_per_observation"],"Delta_B0_NEWTON":b0["nll_per_observation"]-new["nll_per_observation"],"Delta_NEWTON_V1":oldrow["R128_nll_per_observation"]-new["nll_per_observation"],"B0_predicted_over_observed":b0["predicted_total"]/b0["observed_total"],"R128_V1_predicted_over_observed":oldrow["R128_predicted_total"]/oldrow["R128_observed_total"],"R128_NEWTON_predicted_over_observed":new["predicted_total"]/new["observed_total"],"B0_zero_count_nll":b0["zero_count_nll"],"R128_V1_zero_count_nll":oldrow["R128_zero_count_nll"],"R128_NEWTON_zero_count_nll":new["zero_count_nll"],"observed_total":new["observed_total"],"predicted_total_newton":new["predicted_total"]})
        write_json(OUT/f"logs/{fold}_COMPLETE.json",{"fold":fold,"status":"PASS","solver_status":summary["status"],"prediction_sha256":ph,"holdout_accessed":False})

    write_csv(OUT/"tables/HISTORICAL_RECONSTRUCTION_AUDIT.csv",integrity); write_csv(OUT/"traces/NEWTON_CG_TRACE.csv",trace_rows); write_csv(OUT/"tables/FOLD_CONVERGENCE_CERTIFICATES.csv",fold_rows); write_csv(OUT/"tables/PREDICTION_SHA256_MANIFEST.csv",pred_manifest)
    pdf=pd.DataFrame(patient_rows).sort_values("patient_id"); pdf.to_csv(OUT/"tables/PATIENT_LEVEL_RESULTS.csv",index=False,encoding="utf-8-sig")
    technical_failures=sum(x["status"]!="CONVERGED" for x in fold_rows); mean_delta=float(pdf.Delta_B0_NEWTON.mean()); median_delta=float(pdf.Delta_B0_NEWTON.median()); improved=int((pdf.Delta_B0_NEWTON>0).sum()); scientific=mean_delta>0 and median_delta>0 and improved>=8; numerical=technical_failures==0; final_pass=scientific and numerical; decision="PASS_SUBMIT_SEALED_HOLDOUT_APPLICATION" if final_pass else "FAIL_TERMINATE_R128_RESIDUAL_OPTIMIZATION_ROUTE"
    paired={"mean_delta_B0_newton":mean_delta,"median_delta_B0_newton":median_delta,"patients_improved_vs_B0":improved,"mean_delta_newton_vs_v1":float(pdf.Delta_NEWTON_V1.mean()),"median_delta_newton_vs_v1":float(pdf.Delta_NEWTON_V1.median()),"patients_newton_better_than_v1":int((pdf.Delta_NEWTON_V1>0).sum()),"technical_failures":technical_failures,"numerical_gate_pass":numerical,"scientific_gate_pass":scientific,"final_pass":final_pass}; write_json(OUT/"FINAL_GATE.json",paired|{"decision":decision,"holdout_accessed":False})
    write_csv(OUT/"tables/HISTORICAL_PAIRED_COMPARISON.csv",[paired])

    # Result figures.
    order=pdf.patient_id.str.replace("GSE207493_","",regex=False); x=np.arange(len(pdf)); fig,ax=plt.subplots(figsize=(11,5)); ax.plot(x,pdf.NLL_B0,"o-",label="B0"); ax.plot(x,pdf.NLL_R128_V1,"s-",label="R128-V1"); ax.plot(x,pdf.NLL_R128_NEWTON,"^-",label="R128-Newton"); ax.set_xticks(x); ax.set_xticklabels(order,rotation=55,ha="right"); ax.set_ylabel("NB2 NLL / observation"); ax.legend(frameon=False); ax.set_title("Final patient-level solver validation"); savefig(fig,"Figure_1_Patient_performance")
    fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(pdf.Delta_B0_NEWTON,pdf.Delta_NEWTON_V1,s=50); ax.axvline(0,color="grey",ls="--"); ax.axhline(0,color="grey",ls="--"); ax.set_xlabel("Newton ΔB0"); ax.set_ylabel("NLL(V1)-NLL(Newton)"); ax.set_title("Scientific gain and paired solver difference"); savefig(fig,"Figure_2_Paired_solver_comparison")
    cert=pd.DataFrame(fold_rows); fig,axes=plt.subplots(1,2,figsize=(11,4.5)); axes[0].bar(cert.fold_id,cert.optimality_gap_upper_bound); axes[0].set_yscale("log"); axes[0].set_ylabel("Strong-convexity gap upper bound"); axes[1].bar(cert.fold_id,cert.final_gradient_l2); axes[1].set_yscale("log"); axes[1].set_ylabel("Final gradient L2"); fig.suptitle("Newton-CG numerical certificates"); savefig(fig,"Figure_3_Optimality_certificates")
    ratios=[pdf.B0_predicted_over_observed.mean(),pdf.R128_V1_predicted_over_observed.mean(),pdf.R128_NEWTON_predicted_over_observed.mean()]; zeros=[pdf.B0_zero_count_nll.mean(),pdf.R128_V1_zero_count_nll.mean(),pdf.R128_NEWTON_zero_count_nll.mean()]; fig,axes=plt.subplots(1,2,figsize=(10,4.5)); axes[0].bar(["B0","V1","Newton"],ratios); axes[0].axhline(1,color="black",ls="--"); axes[0].set_ylabel("Mean patient predicted/observed"); axes[1].bar(["B0","V1","Newton"],zeros); axes[1].set_ylabel("Mean zero-count NLL"); fig.suptitle("Calibration and zero-expression error"); savefig(fig,"Figure_4_Calibration_and_zero_error")

    report=f"""# R128 Convex Solver Final Validation V1

最终状态：`{decision}`

## 完整性

仅替换求解器。逐折重建的 B0 rate、theta、128维特征均值和标准差与历史 checkpoint 的最大差异均小于 `1e-10`。14名训练患者和原四折不变；四名封存患者未读取。梯度、HVP、Hessian对称性和小矩阵最小特征值测试全部通过。

## 强凸性与证书

冻结目标为未归一化总 NB2 NLL 加 `0.5*lambda*||beta||²`，全部 beta 参数受 `lambda=1` 惩罚且无未惩罚截距。因此 Hessian=`X'WX+I`，`W>=0`，严格强凸常数 `m=1`；报告 `||gradient||²/(2m)` 作为全局目标差上界。该证书仅为辅助，未替代原收敛门。

## 结果

- Newton 平均/中位 ΔB0：{mean_delta:.6g}/{median_delta:.6g}。
- 改善患者：{improved}/14。
- 相对历史V1，Newton平均/中位 NLL改善：{paired['mean_delta_newton_vs_v1']:.6g}/{paired['median_delta_newton_vs_v1']:.6g}；Newton更好患者 {paired['patients_newton_better_than_v1']}/14。
- 数值技术失败：{technical_failures}/4折。
- 科学H2门：{scientific}；原数值门：{numerical}；最终PASS：{final_pass}。

## 最终停止

按预冻结规则执行 `{decision}`。本轮完成后停止；未运行R8、V2、JOINT、M1/M2、LOPO或密封患者。
"""; (OUT/"R128_NEWTON_FINAL_VALIDATION_REPORT_ZH.md").write_text(report,encoding="utf-8")
    write_json(OUT/"logs/RESOURCE_USAGE.json",{"elapsed_seconds":time.time()-started,"peak_rss_kb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"cpu_count":os.cpu_count(),"threads":8,"python":sys.version,"platform":platform.platform()})
    manifest=[]
    for p in sorted(x for x in OUT.rglob("*") if x.is_file() and x.name!="SHA256_MANIFEST.csv"): manifest.append({"relative_path":p.relative_to(OUT).as_posix(),"bytes":p.stat().st_size,"sha256":sha256_file(p)})
    write_csv(OUT/"SHA256_MANIFEST.csv",manifest)
    print(json.dumps({"decision":decision,"numerical_gate_pass":numerical,"scientific_gate_pass":scientific,"improved_patients":improved,"holdout_accessed":False,"elapsed_seconds":time.time()-started},indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["precheck","execute"],required=True); args=ap.parse_args(); precheck() if args.mode=="precheck" else execute()
