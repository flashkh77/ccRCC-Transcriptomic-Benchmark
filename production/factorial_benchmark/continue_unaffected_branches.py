from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_predictor as rp

RUN = rp.RUN


def append_csv(path, rows):
    frame = pd.DataFrame(rows)
    if path.exists():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def run():
    yI=sp.load_npz(RUN/"features/shared/INFERENCE_COUNTS_7373x11050.npz").tocsr()
    meta=np.load(RUN/"features/shared/CELL_METADATA.npz",allow_pickle=False)
    patients=meta["patients"].astype(str); keys=meta["keys"].astype(str); xI,depth=rp.src.normalize_inference(yI)
    seed_rows=[]; stability=[]; traces=[]; conv=[]; manifests=[]; perm_rows=[]; blockers=[]
    first_path=RUN/"predictions/FOLD_1_LOCKED_PREDICTIONS.npz"
    if first_path.exists() and not (RUN/"results/07_PREDICTION_LOCK_MANIFEST.csv").exists():
        locked=np.load(first_path,allow_pickle=False); model_keys=sorted(k for k in locked.files if k not in {"cell_keys","patients","theta"})
        first={"fold_id":"FOLD_1","path":str(first_path),"sha256":rp.sha256_file(first_path),"canonical_content_sha256":rp.array_hash(*[locked[k] for k in model_keys]),"cells":len(locked["cell_keys"]),"models":"|".join(model_keys),"locked_before_scoring":True,"validation_score_accessed_by_predictor":False,"recovered_manifest_only":True}
        append_csv(RUN/"results/07_PREDICTION_LOCK_MANIFEST.csv",[first])
    for fi,(fold,val_patients) in enumerate(rp.FOLDS.items()):
        if fold=="FOLD_1":
            blockers.append({"fold_id":fold,"branch":"ALL","status":"REUSE_LOCKED_OUTPUT","reason":"completed before blocker; no rerun"}); continue
        idx=np.load(RUN/f"features/shared/{fold}_INDEX.npz"); tr=idx["train_indices"]; va=idx["validation_indices"]
        ytr=sp.load_npz(RUN/f"features/shared/{fold}_TRAIN_SCORE_COUNTS.npz").tocsr()
        rate0=rp.src.b0_rate(ytr,depth[tr]); theta,theta_status,_=rp.src.estimate_theta_mom(ytr,depth[tr],rate0)
        if theta_status!="PASS": raise RuntimeError(f"THETA_GATE:{fold}:{theta_status}")
        mu0tr=depth[tr,None]*rate0[None,:]; mu0va=depth[va,None]*rate0[None,:]
        svd=TruncatedSVD(n_components=128,n_iter=7,random_state=rp.OUTER_SEEDS[fi]); rawtr=svd.fit_transform(xI[tr]); rawva=svd.transform(xI[va])
        s128tr,m128,sd128=rp.standardize_train(rawtr); s128va=rp.standardize_apply(rawva,m128,sd128)
        s8tr,m8,sd8=rp.standardize_train(rawtr[:,:8]); s8va=rp.standardize_apply(rawva[:,:8],m8,sd8)
        models={"SVD8":(s8tr,s8va),"SVD128":(s128tr,s128va)}
        ks=[128] if fold=="FOLD_2" else [8,128]
        if fold=="FOLD_2": blockers.append({"fold_id":fold,"branch":"NMF8","status":"BLOCKED_NO_VALID_SEED","reason":"original 10 frozen seeds exhausted; not rerun"})
        for k in ks:
            fitted=[]
            for seed in rp.NMF_SEEDS:
                t0=time.time(); model,w,z,scale,diag=rp.normalized_nmf(xI[tr],k,seed); diag.update({"fold_id":fold,"elapsed_seconds":time.time()-t0,"execution_segment":"UNAFFECTED_BRANCH_CONTINUATION"}); seed_rows.append(diag); append_csv(RUN/"results/02_NMF_SEED_RESULTS.csv",[diag]); fitted.append((model,w,z,scale,diag))
            valid=[q for q in fitted if q[4]["valid"]]
            if not valid:
                blockers.append({"fold_id":fold,"branch":f"NMF{k}","status":"BLOCKED_NO_VALID_SEED","reason":"10 frozen seeds exhausted"}); continue
            selected=min(valid,key=lambda q:(q[4]["normalized_objective"],q[4]["seed"])); model,w,z,scale,diag=selected
            zva1=model.transform(xI[va])*scale[None,:]; zva2=model.transform(xI[va])*scale[None,:]
            if not np.array_equal(zva1,zva2) or np.any(zva1<0):
                blockers.append({"fold_id":fold,"branch":f"NMF{k}","status":"PROJECTION_IMPLEMENTATION_BLOCKED","reason":"determinism/nonnegative gate"}); continue
            comps=[]; ranks=[]
            for other in valid:
                if other[4]["seed"]==diag["seed"]: continue
                if k==8: comps.append(rp.matched_median_cosine(w,other[1]))
                else:
                    ov,ra,rb=rp.rowspace_overlap(w,other[1],k); comps.append(ov); ranks.append((ra,rb))
            vals=np.asarray([q[4]["normalized_objective"] for q in valid]); ratio=float((np.quantile(vals,.75)-np.quantile(vals,.25))/max(np.median(vals),1e-300))
            stable=(len(valid)>=8 and ratio<=.05 and sum(v>=(.70 if k==8 else .75) for v in comps)>=7 and (k==8 or np.median(comps)>=.80))
            row={"fold_id":fold,"k":k,"valid_seeds":len(valid),"selected_seed":diag["seed"],"objective_iqr_over_median":ratio,"comparison_median":float(np.median(comps)),"comparisons_passing":sum(v>=(.70 if k==8 else .75) for v in comps),"required_comparisons":7,"minimum_rank":min([min(x) for x in ranks],default=k),"seed_stability_status":"PASS" if stable else "FAIL_SEED_UNSTABLE"}
            stability.append(row); append_csv(RUN/"results/03_NMF_SEED_STABILITY.csv",[row])
            ftr,mean,sd=rp.standardize_train(z); fva=rp.standardize_apply(zva1,mean,sd); models[f"NMF{k}"]=(ftr,fva)
            np.savez_compressed(RUN/f"features/{fold}_NMF{k}_SELECTED.npz",W=w.astype(np.float32),scale=scale,mean=mean,sd=sd,selected_seed=diag["seed"])

        rng=np.random.default_rng(rp.RP_SEEDS[fi]); R=rng.normal(0,1/np.sqrt(128),size=(11050,128)); rtr=xI[tr]@R; rva=xI[va]@R; rtr,mr,sr=rp.standardize_train(rtr); rva=rp.standardize_apply(rva,mr,sr); models["RP128"]=(rtr,rva)
        train_perm,a1=rp.patient_depth_permutation(tr,patients,depth,rp.TRAIN_PERM_SEEDS[fi]); test_perm,a2=rp.patient_depth_permutation(va,patients,depth,rp.TEST_PERM_SEEDS[fi])
        for a in a1: a.update({"fold_id":fold,"control":"TRAIN_PERM128"})
        for a in a2: a.update({"fold_id":fold,"control":"TEST_PERM128"})
        perm_rows.extend(a1+a2)
        preds={"B0":mu0va.astype(np.float32)}; genuine=None
        order=[m for m in ["NMF8","NMF128","SVD8","SVD128","RP128"] if m in models]
        for name in order:
            ftr,fva=models[name]; beta,trc,summ=rp.newton_fit(ftr,ytr,mu0tr,theta,fold,name); traces.extend(trc); conv.append(summ); preds[name]=rp.predict(mu0va,fva,beta).astype(np.float32)
            np.savez_compressed(RUN/f"checkpoints/{fold}_{name}.npz",beta=beta,theta=theta,rate0=rate0)
            if name=="SVD128": genuine=beta
        beta,trc,summ=rp.newton_fit(s128tr[train_perm],ytr,mu0tr,theta,fold,"TRAIN_PERM128"); traces.extend(trc); conv.append(summ); preds["TRAIN_PERM128"]=rp.predict(mu0va,s128va,beta).astype(np.float32)
        preds["TEST_PERM128"]=rp.predict(mu0va,s128va[test_perm],genuine).astype(np.float32)
        conv.append({"fold_id":fold,"model":"TEST_PERM128","status":"REUSED_GENUINE_SVD128_BETA","iterations_completed":0,"initial_objective":np.nan,"final_objective":np.nan,"final_gradient_l2":np.nan,"final_gradient_max":np.nan,"total_cg_iterations":0,"elapsed_seconds":0})
        path=RUN/f"predictions/{fold}_LOCKED_PREDICTIONS.npz"; np.savez_compressed(path,cell_keys=keys[va],patients=patients[va],theta=np.asarray(theta),**preds)
        man={"fold_id":fold,"path":str(path),"sha256":rp.sha256_file(path),"canonical_content_sha256":rp.array_hash(*[preds[k] for k in sorted(preds)]),"cells":int(va.size),"models":"|".join(sorted(preds)),"locked_before_scoring":True,"validation_score_accessed_by_predictor":False}; manifests.append(man); append_csv(RUN/"results/07_PREDICTION_LOCK_MANIFEST.csv",[man])
        rp.write_json(RUN/f"logs/{fold}_PREDICTOR_COMPLETE.json",{"status":"PASS_WITH_BRANCH_BLOCKERS" if fold=="FOLD_2" else "PASS","prediction_sha256":man["sha256"],"sealed_score_accessed":False})
        append_csv(RUN/"results/04_DECODER_CONVERGENCE.csv",conv); conv=[]
        append_csv(RUN/"results/05_OPTIMIZATION_TRACE.csv",traces); traces=[]
        append_csv(RUN/"results/06_PERMUTATION_AUDIT.csv",perm_rows); perm_rows=[]
    append_csv(RUN/"results/00_BRANCH_BLOCKERS.csv",blockers)
    rp.write_json(RUN/"logs/PREDICTOR_STATUS.json",{"status":"COMPLETED_WITH_NMF8_FOLD2_BLOCKER","original_failure":"NMF_NO_VALID_SEED:FOLD_2:8","rerun_of_failed_branch":False,"unaffected_branches_continued":True,"sealed_patients_accessed":False,"validation_score_accessed":False})


if __name__=="__main__": run()
