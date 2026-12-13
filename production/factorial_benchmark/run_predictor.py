from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
import types
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.decomposition import MiniBatchNMF, TruncatedSVD

RUN = Path(os.environ.get("CCRCC_RUN_ROOT", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ["CCRCC_LOCAL_ROOT"])
SOURCE_SCRIPT = Path(os.environ.get("CCRCC_SOURCE_SCRIPT", ROOT / "Paper1_Hypothesis_Driven_State_Evidence_V1/scripts/run_hypothesis_state_evidence.py"))
LOADER_DIR = Path(os.environ.get("CCRCC_LOADER_DIR", ROOT / "Paper1_K8_Smoke_Counts_Loader_Hotfix_V1/src"))
HIST_CKPT = Path(os.environ.get("CCRCC_HIST_CKPT", ROOT / "Paper1_R128_Convex_Solver_Final_Validation_V1/checkpoints"))

FOLDS = {
    "FOLD_1": ["GSE207493_RCC112", "GSE207493_RCC103", "GSE207493_RCC96"],
    "FOLD_2": ["GSE207493_RCC84", "GSE207493_RCC81", "GSE207493_RCC87"],
    "FOLD_3": ["GSE207493_RCC104", "GSE207493_RCC116", "GSE207493_RCC114", "GSE207493_RCC120"],
    "FOLD_4": ["GSE207493_RCC101", "GSE207493_RCC99", "GSE207493_RCC94", "GSE207493_RCC106"],
}
OUTER_SEEDS = [20261301, 20261302, 20261303, 20261304]
NMF_SEEDS = list(range(20262201, 20262211))
RP_SEEDS = list(range(20262301, 20262305))
TRAIN_PERM_SEEDS = list(range(20262401, 20262405))
TEST_PERM_SEEDS = list(range(20262501, 20262505))
L2 = 1.0
MAX_OUTER = 120
CG_TOL = 1e-4
CG_MAXITER = 25
OBJ_TOL = 1e-7
PARAM_TOL = 2e-4
CONSECUTIVE = 5
ETA_LIMIT = 30.0


def load_source():
    sys.path.insert(0, str(LOADER_DIR))
    if "resource" not in sys.modules:
        shim = types.ModuleType("resource")
        shim.RUSAGE_SELF = 0
        shim.getrusage = lambda *_: types.SimpleNamespace(ru_maxrss=0)
        sys.modules["resource"] = shim
    spec = importlib.util.spec_from_file_location("frozen_source_functions", SOURCE_SCRIPT)
    mod = importlib.util.module_from_spec(spec); assert spec.loader is not None; spec.loader.exec_module(mod)
    return mod


src = load_source()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def array_hash(*arrays) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(str(a.dtype).encode()); h.update(np.asarray(a.shape, np.int64).tobytes()); h.update(a.tobytes())
    return h.hexdigest().upper()


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def standardize_train(x):
    x = np.asarray(x, np.float64); mean = x.mean(0); sd = x.std(0); sd[sd < 1e-8] = 1.0
    return (x - mean) / sd, mean, sd


def standardize_apply(x, mean, sd):
    return (np.asarray(x, np.float64) - mean) / sd


def nb2_loss_grad(beta, x, y, mu0, theta, need_grad=True):
    eta = x @ beta
    if not np.all(np.isfinite(eta)) or np.max(np.abs(eta)) > ETA_LIMIT:
        return np.inf, None, None, None
    mu = mu0 * np.exp(eta)
    loss = float(np.sum((y + theta) * np.log(theta + mu) - y * np.log(mu)) + 0.5 * L2 * np.sum(beta * beta))
    if not need_grad:
        return loss, None, None, None
    g_eta = theta * (mu - y) / (theta + mu)
    h_eta = theta * mu * (theta + y) / ((theta + mu) ** 2)
    grad = x.T @ g_eta + L2 * beta
    hdiag = (x * x).T @ h_eta + L2
    return loss, grad, hdiag, h_eta


def newton_fit(x, y_sparse, mu0, theta, fold, model):
    y = y_sparse.toarray().astype(np.float64)
    beta = np.zeros((x.shape[1], y.shape[1]), np.float64)
    trace = []; consecutive = 0; status = "MAX_ITER"; started = time.time(); total_cg = 0
    for iteration in range(MAX_OUTER + 1):
        loss, grad, hdiag, h_eta = nb2_loss_grad(beta, x, y, mu0, theta, True)
        if not np.isfinite(loss) or grad is None or not np.all(np.isfinite(grad)):
            status = "NONFINITE_OBJECTIVE_OR_GRADIENT"; break
        grad_l2 = float(np.linalg.norm(grad)); grad_max = float(np.max(np.abs(grad)))
        if iteration == MAX_OUTER:
            trace.append({"fold_id":fold,"model":model,"iteration":iteration,"objective":loss,"gradient_l2":grad_l2,"gradient_max":grad_max,"relative_objective_change":np.nan,"max_beta_change":np.nan,"step":0.0,"cg_iterations":0,"backtracks":0,"elapsed_seconds":time.time()-started})
            break
        shape = beta.shape
        def mv(flat):
            v = flat.reshape(shape)
            return (x.T @ (h_eta * (x @ v)) + L2 * v).ravel()
        def pmv(flat):
            return (flat.reshape(shape) / np.maximum(hdiag, 1e-12)).ravel()
        A = LinearOperator((beta.size, beta.size), matvec=mv, dtype=np.float64)
        M = LinearOperator((beta.size, beta.size), matvec=pmv, dtype=np.float64)
        cnt = [0]
        direction_flat, info = cg(A, -grad.ravel(), tol=CG_TOL, atol=0.0, maxiter=CG_MAXITER, M=M, callback=lambda _: cnt.__setitem__(0, cnt[0] + 1))
        total_cg += cnt[0]; direction = direction_flat.reshape(shape); directional = float(np.sum(grad * direction))
        if not np.all(np.isfinite(direction)) or directional >= 0:
            status = "INVALID_NEWTON_DIRECTION"; break
        step = 1.0; accepted = False
        for backtracks in range(31):
            candidate = beta + step * direction
            candidate_loss = nb2_loss_grad(candidate, x, y, mu0, theta, False)[0]
            if np.isfinite(candidate_loss) and candidate_loss <= loss + 1e-4 * step * directional:
                accepted = True; break
            step *= 0.5
        if not accepted:
            status = "LINE_SEARCH_FAIL"; break
        rel = float(abs(loss - candidate_loss) / max(abs(loss), 1.0)); change = float(np.max(np.abs(candidate - beta)))
        trace.append({"fold_id":fold,"model":model,"iteration":iteration,"objective":loss,"candidate_objective":candidate_loss,"gradient_l2":grad_l2,"gradient_max":grad_max,"relative_objective_change":rel,"max_beta_change":change,"step":step,"cg_iterations":cnt[0],"cg_info":int(info),"backtracks":backtracks,"elapsed_seconds":time.time()-started})
        beta = candidate; consecutive = consecutive + 1 if rel < OBJ_TOL and change < PARAM_TOL else 0
        if consecutive >= CONSECUTIVE:
            status = "CONVERGED"; break
    final_loss, final_grad, _, _ = nb2_loss_grad(beta, x, y, mu0, theta, True)
    summary = {"fold_id":fold,"model":model,"status":status,"iterations_completed":int(trace[-1]["iteration"] if trace else 0),"initial_objective":float(trace[0]["objective"] if trace else np.nan),"final_objective":float(final_loss),"final_gradient_l2":float(np.linalg.norm(final_grad)) if final_grad is not None else np.nan,"final_gradient_max":float(np.max(np.abs(final_grad))) if final_grad is not None else np.nan,"total_cg_iterations":total_cg,"elapsed_seconds":time.time()-started}
    return beta, trace, summary


def predict(mu0, x, beta):
    eta = x @ beta
    if not np.all(np.isfinite(eta)) or np.max(np.abs(eta)) > ETA_LIMIT:
        raise FloatingPointError("INVALID_PREDICTION_ETA")
    mu = mu0 * np.exp(eta)
    if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
        raise FloatingPointError("INVALID_PREDICTION_MU")
    return mu


def patient_depth_permutation(indices, patients, depth, seed):
    rng = np.random.default_rng(seed); out = np.arange(indices.size); audit = []
    for p in sorted(set(patients[indices])):
        local = np.where(patients[indices] == p)[0]
        ordered = local[np.argsort(depth[indices][local], kind="mergesort")]
        q = min(5, len(local) // 2)
        if q < 1:
            raise RuntimeError("PERMUTATION_STRATUM_TOO_SMALL")
        for group_id, grp in enumerate(np.array_split(ordered, q), 1):
            if grp.size < 2:
                raise RuntimeError("PERMUTATION_GROUP_TOO_SMALL")
            shift = int(rng.integers(1, grp.size))
            out[grp] = np.roll(out[grp], shift)
            audit.append({"patient_id":p,"group_id":group_id,"n":int(grp.size),"depth_min":float(depth[indices][grp].min()),"depth_max":float(depth[indices][grp].max()),"shift":shift})
    if np.any(out == np.arange(indices.size)):
        raise RuntimeError("PERMUTATION_FIXED_POINT")
    return out, audit


def normalized_nmf(xtr, k, seed):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = MiniBatchNMF(n_components=k, init="random", random_state=seed, beta_loss="frobenius", max_iter=300, tol=1e-4, batch_size=256, alpha_W=0.0, alpha_H=0.0, l1_ratio=0.0, max_no_improvement=30, fresh_restarts=False)
        z0 = model.fit_transform(xtr)
    h = np.asarray(model.components_, np.float64); scale = h.sum(1)
    finite = bool(np.all(np.isfinite(h)) and np.all(np.isfinite(z0)) and np.all(scale > 0))
    w = h / scale[:, None]; z = z0 * scale[None, :]
    rel = float(np.linalg.norm(z @ w - z0 @ h) / max(np.linalg.norm(z0 @ h), 1e-300))
    warning_text = " | ".join(str(v.message) for v in caught)
    valid = finite and int(model.n_iter_) < 300 and not any("converg" in str(v.message).lower() for v in caught) and rel <= 1e-10
    objective = 0.5 * float(model.reconstruction_err_ ** 2)
    return model, w, z, scale, {"seed":seed,"k":k,"objective":objective,"normalized_objective":objective/(xtr.shape[0]*xtr.shape[1]),"n_iter":int(model.n_iter_),"finite":finite,"warnings":warning_text,"normalization_relative_error":rel,"simplex_error":float(np.max(np.abs(w.sum(1)-1))),"valid":valid}


def matched_median_cosine(a, b):
    c = (a @ b.T) / np.maximum(np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(b,axis=1)[None,:],1e-300)
    i,j = linear_sum_assignment(-c)
    return float(np.median(c[i,j]))


def rowspace_overlap(a, b, k):
    _, sa, vta = np.linalg.svd(a, full_matrices=False)
    _, sb, vtb = np.linalg.svd(b, full_matrices=False)
    tol_a = sa.max(initial=0.0) * max(a.shape) * np.finfo(float).eps
    tol_b = sb.max(initial=0.0) * max(b.shape) * np.finfo(float).eps
    rank_a = int(np.sum(sa > tol_a)); rank_b = int(np.sum(sb > tol_b))
    qa = vta[:rank_a].T; qb = vtb[:rank_b].T
    return float(np.sum((qa.T @ qb)**2)/k), rank_a, rank_b


def unit_tests():
    rng=np.random.default_rng(20262699); x=rng.normal(size=(8,4)); y=rng.poisson(1.2,size=(8,5)).astype(float); mu0=rng.uniform(.2,2,size=(8,5)); beta=rng.normal(scale=.02,size=(4,5)); theta=2.0
    loss,grad,_,h=nb2_loss_grad(beta,x,y,mu0,theta,True); eps=1e-6; errs=[]
    for r,c in [(0,0),(2,3),(3,4)]:
        bp=beta.copy(); bm=beta.copy(); bp[r,c]+=eps; bm[r,c]-=eps
        num=(nb2_loss_grad(bp,x,y,mu0,theta,False)[0]-nb2_loss_grad(bm,x,y,mu0,theta,False)[0])/(2*eps)
        errs.append(abs(num-grad[r,c])/max(1,abs(num),abs(grad[r,c])))
    rows=[{"test":"nb2_gradient_fd","value":max(errs),"threshold":1e-5,"status":"PASS" if max(errs)<1e-5 else "FAIL"},{"test":"beta_zero_b0","value":0,"threshold":0,"status":"PASS" if np.array_equal(predict(mu0,x,np.zeros_like(beta)),mu0) else "FAIL"},{"test":"max_outer","value":MAX_OUTER,"threshold":120,"status":"PASS" if MAX_OUTER==120 else "FAIL"},{"test":"ridge_lambda","value":L2,"threshold":1,"status":"PASS" if L2==1 else "FAIL"}]
    return rows


def main():
    started=time.time(); tests=unit_tests(); write_csv(RUN/"tests/NONFIT_REGRESSION_TESTS.csv",tests)
    if not all(r["status"]=="PASS" for r in tests): raise RuntimeError("NONFIT_GATE_FAILED")
    yI=sp.load_npz(RUN/"features/shared/INFERENCE_COUNTS_7373x11050.npz").tocsr(); meta=np.load(RUN/"features/shared/CELL_METADATA.npz",allow_pickle=False); patients=meta["patients"].astype(str); keys=meta["keys"].astype(str)
    xI,depth=src.normalize_inference(yI)
    all_seed=[]; stability=[]; trace_all=[]; convergence=[]; pred_manifest=[]; reuse=[]; perm_audit=[]
    for fi,(fold,val_patients) in enumerate(FOLDS.items()):
        idx=np.load(RUN/f"features/shared/{fold}_INDEX.npz"); tr=idx["train_indices"]; va=idx["validation_indices"]
        ytr=sp.load_npz(RUN/f"features/shared/{fold}_TRAIN_SCORE_COUNTS.npz").tocsr()
        if ytr.shape!=(tr.size,2734): raise RuntimeError("TRAIN_SCORE_SHAPE_MISMATCH")
        rate0=src.b0_rate(ytr,depth[tr]); theta,theta_status,_=src.estimate_theta_mom(ytr,depth[tr],rate0)
        if theta_status!="PASS": raise RuntimeError(f"THETA_GATE:{fold}:{theta_status}")
        mu0tr=depth[tr,None]*rate0[None,:]; mu0va=depth[va,None]*rate0[None,:]
        svd=TruncatedSVD(n_components=128,n_iter=7,random_state=OUTER_SEEDS[fi]); rawtr=svd.fit_transform(xI[tr]); rawva=svd.transform(xI[va])
        s128tr,m128,s128=standardize_train(rawtr); s128va=standardize_apply(rawva,m128,s128)
        s8tr,m8,s8=standardize_train(rawtr[:,:8]); s8va=standardize_apply(rawva[:,:8],m8,s8)
        hist=HIST_CKPT/f"{fold}_R128_NEWTON.npz"
        old=np.load(hist) if hist.exists() else None
        checks={"fold_id":fold,"historical_checkpoint_exists":hist.exists(),"historical_checkpoint_sha256":sha256_file(hist) if hist.exists() else "NA","historical_normalized_array_fingerprint":"NOT_AVAILABLE","direct_reuse_status":"FAIL_REFIT_REQUIRED"}
        if old is not None:
            checks.update({"rate0_max_abs_diff":float(np.max(np.abs(rate0-old["rate0"]))),"theta_abs_diff":float(abs(theta-float(old["theta"]))),"mean_max_abs_diff":float(np.max(np.abs(m128-old["feature_mean"]))),"sd_max_abs_diff":float(np.max(np.abs(s128-old["feature_sd"])))})
        reuse.append(checks)

        models={"SVD8":(s8tr,s8va),"SVD128":(s128tr,s128va)}
        for k in (8,128):
            fitted=[]
            for seed in NMF_SEEDS:
                t0=time.time(); model,w,z,scale,diag=normalized_nmf(xI[tr],k,seed); diag.update({"fold_id":fold,"elapsed_seconds":time.time()-t0}); all_seed.append(diag); fitted.append((model,w,z,scale,diag))
            valid=[q for q in fitted if q[4]["valid"]]
            if not valid: raise RuntimeError(f"NMF_NO_VALID_SEED:{fold}:{k}")
            selected=min(valid,key=lambda q:(q[4]["normalized_objective"],q[4]["seed"])); model,w,z,scale,diag=selected
            zva1=model.transform(xI[va])*scale[None,:]; zva2=model.transform(xI[va])*scale[None,:]
            if not np.array_equal(zva1,zva2) or np.any(zva1<0): raise RuntimeError(f"NMF_PROJECTION_GATE:{fold}:{k}")
            comparisons=[]; rank_notes=[]
            for other in valid:
                if other[4]["seed"]==diag["seed"]: continue
                if k==8: comparisons.append(matched_median_cosine(w,other[1]))
                else:
                    ov,ra,rb=rowspace_overlap(w,other[1],k); comparisons.append(ov); rank_notes.append((ra,rb))
            vals=np.asarray([q[4]["normalized_objective"] for q in valid]); ratio=float((np.quantile(vals,.75)-np.quantile(vals,.25))/max(np.median(vals),1e-300))
            stable=(len(valid)>=8 and ratio<=.05 and sum(v>=(.70 if k==8 else .75) for v in comparisons)>=7 and (k==8 or (np.median(comparisons)>=.80)))
            stability.append({"fold_id":fold,"k":k,"valid_seeds":len(valid),"selected_seed":diag["seed"],"objective_iqr_over_median":ratio,"comparison_median":float(np.median(comparisons)),"comparisons_passing":sum(v>=(.70 if k==8 else .75) for v in comparisons),"required_comparisons":7,"minimum_rank":min([min(x) for x in rank_notes],default=k),"seed_stability_status":"PASS" if stable else "FAIL_SEED_UNSTABLE"})
            ftr,mean,sd=standardize_train(z); fva=standardize_apply(zva1,mean,sd); models[f"NMF{k}"]=(ftr,fva)
            np.savez_compressed(RUN/f"features/{fold}_NMF{k}_SELECTED.npz",W=w.astype(np.float32),scale=scale,mean=mean,sd=sd,selected_seed=diag["seed"])

        rng=np.random.default_rng(RP_SEEDS[fi]); R=rng.normal(0,1/np.sqrt(128),size=(11050,128)); rtr=xI[tr]@R; rva=xI[va]@R; rtr,mr,sr=standardize_train(rtr); rva=standardize_apply(rva,mr,sr); models["RP128"]=(rtr,rva)
        train_perm,a1=patient_depth_permutation(tr,patients,depth,TRAIN_PERM_SEEDS[fi]); test_perm,a2=patient_depth_permutation(va,patients,depth,TEST_PERM_SEEDS[fi]);
        for a in a1: a.update({"fold_id":fold,"control":"TRAIN_PERM128"})
        for a in a2: a.update({"fold_id":fold,"control":"TEST_PERM128"})
        perm_audit.extend(a1+a2)

        predictions={"B0":mu0va.astype(np.float32)}; genuine_beta=None
        for model_name in ["NMF8","NMF128","SVD8","SVD128","RP128"]:
            ftr,fva=models[model_name]; beta,trace,summary=newton_fit(ftr,ytr,mu0tr,theta,fold,model_name); trace_all.extend(trace); convergence.append(summary); predictions[model_name]=predict(mu0va,fva,beta).astype(np.float32)
            np.savez_compressed(RUN/f"checkpoints/{fold}_{model_name}.npz",beta=beta,theta=theta,rate0=rate0)
            if model_name=="SVD128": genuine_beta=beta
        beta,trace,summary=newton_fit(s128tr[train_perm],ytr,mu0tr,theta,fold,"TRAIN_PERM128"); trace_all.extend(trace); convergence.append(summary); predictions["TRAIN_PERM128"]=predict(mu0va,s128va,beta).astype(np.float32)
        predictions["TEST_PERM128"]=predict(mu0va,s128va[test_perm],genuine_beta).astype(np.float32)
        convergence.append({"fold_id":fold,"model":"TEST_PERM128","status":"REUSED_GENUINE_SVD128_BETA","iterations_completed":0,"initial_objective":np.nan,"final_objective":np.nan,"final_gradient_l2":np.nan,"final_gradient_max":np.nan,"total_cg_iterations":0,"elapsed_seconds":0})
        path=RUN/f"predictions/{fold}_LOCKED_PREDICTIONS.npz"; np.savez_compressed(path,cell_keys=keys[va],patients=patients[va],theta=np.asarray(theta),**predictions)
        pred_manifest.append({"fold_id":fold,"path":str(path),"sha256":sha256_file(path),"canonical_content_sha256":array_hash(*[predictions[k] for k in sorted(predictions)]),"cells":int(va.size),"models":"|".join(sorted(predictions)),"locked_before_scoring":True,"validation_score_accessed_by_predictor":False})
        write_json(RUN/f"logs/{fold}_PREDICTOR_COMPLETE.json",{"status":"PASS","prediction_sha256":pred_manifest[-1]["sha256"],"sealed_score_accessed":False})

    write_csv(RUN/"results/01_SVD128_REUSE_VALIDATION.csv",reuse); write_csv(RUN/"results/02_NMF_SEED_RESULTS.csv",all_seed); write_csv(RUN/"results/03_NMF_SEED_STABILITY.csv",stability); write_csv(RUN/"results/04_DECODER_CONVERGENCE.csv",convergence); write_csv(RUN/"results/05_OPTIMIZATION_TRACE.csv",trace_all); write_csv(RUN/"results/06_PERMUTATION_AUDIT.csv",perm_audit); write_csv(RUN/"results/07_PREDICTION_LOCK_MANIFEST.csv",pred_manifest)
    write_json(RUN/"logs/PREDICTOR_STATUS.json",{"status":"PASS","elapsed_seconds":time.time()-started,"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":__import__("sklearn").__version__,"sealed_patients_accessed":False,"validation_score_accessed":False})


if __name__=="__main__": main()
