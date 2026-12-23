"""Independent replay/audit of original 12 retained datasets. Run from package directory."""
from __future__ import annotations
import argparse, hashlib, json, pickle, sys, platform
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, fetch_covtype, load_wine, load_breast_cancer, make_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits
import frozen_core as core

ROOT = Path(__file__).resolve().parent
MODELS = ("SVM", "kNN", "RF", "XGB")
INFO = json.loads((ROOT/"data/dataset_specs.json").read_text())
NAMES = list(INFO["specs"])
ARMS = ("X", "D", "H", "Hdist")
TOL = 1e-7
SEED = 42

def load_data(name, smoke, outer):
    if smoke:
        x, y = make_classification(n_samples=90,n_features=6,n_informative=4,n_classes=3,random_state=12)
        X = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
        X["cat"] = np.where(X.f0>0,"a","b")
        X.iloc[0:3,1] = np.nan
        cat=["cat"]; y=y.astype(str); ids=np.arange(len(y))
        plan = list(StratifiedKFold(2,shuffle=True,random_state=42).split(X,y))
    else:
        spec=INFO["specs"][name]; oid=spec["openml_id"]; source=spec["source"]
        b=globals()[source["identifier"]](as_frame=True) if oid is None else fetch_openml(data_id=int(oid),as_frame=True)
        if oid is not None:
            det=b.details
            assert int(det["id"])==int(oid) and int(det["version"])==int(spec["openml_version"])
            assert not spec["source_md5"] or det.get("md5_checksum")==spec["source_md5"]
        X=b.data.reset_index(drop=True) if isinstance(b.data,pd.DataFrame) else pd.DataFrame(b.data,columns=b.feature_names)
        X.columns=X.columns.map(str); y0=pd.Series(np.asarray(b.target).ravel()); assert not y0.isna().any()
        y=y0.astype(str).to_numpy(); cat=spec["categorical_columns"]
        assert (len(X),X.shape[1],len(set(y)))==(spec["n"],spec["d"],spec["classes"])
        assert sorted(set(y))==spec["label_values"] and set(X.columns)==set(cat+spec["numerical_columns"])
        for c in cat: X[c]=X[c].astype(object).replace("?",np.nan)
        a=outer.query("dataset==@name").sort_values("row_id")
        ids=a.row_id.to_numpy(dtype=int); assert len(np.unique(ids))==len(ids)
        X=X.iloc[ids].reset_index(drop=True).copy(); y=y[ids]
        h=hashlib.sha256(pd.util.hash_pandas_object(X,index=False).to_numpy(dtype="<u8").tobytes()+pd.util.hash_pandas_object(pd.Series(y),index=False).to_numpy(dtype="<u8").tobytes()).hexdigest()
        digest=hashlib.sha256(np.column_stack([ids,a.test_fold.to_numpy()]).astype("<i8").tobytes()).hexdigest()
        assert h==INFO["prior"][name]["sample_data_sha256"],f"{name}: sampled raw table differs from archived run"
        assert digest==INFO["prior"][name]["assignment_sha256"],f"{name}: frozen split hash differs"
        plan=[(np.flatnonzero(a.test_fold.to_numpy()!=i),np.flatnonzero(a.test_fold.to_numpy()==i)) for i in range(5)]
    return dict(X=X,y=y,ids=ids,cat=cat,groups=pd.util.hash_pandas_object(X,index=False).to_numpy(dtype=np.uint64)),plan

def inner_splits(d,name,i,tr,inner,smoke):
    if smoke:
        return [(tr[a],tr[b]) for a,b in StratifiedKFold(2,shuffle=True,random_state=142+i).split(tr,d["y"][tr])]
    a=inner.query("dataset==@name and outer_fold==@i")
    pairs=[]
    for j in range(3):
        ids=a.loc[a.inner_fold.eq(j),"row_id"].to_numpy()
        b=tr[np.isin(d["ids"][tr],ids)]
        assert len(b)==len(ids)
        aa=tr[~np.isin(tr,b)]
        pairs.append((aa,b))
    assert np.array_equal(np.sort(np.concatenate([b for _,b in pairs])),np.sort(tr))
    return pairs

def audited_bank(d,ref,q,yref,k,specs,log,ctx):
    overlap=int(np.intersect1d(d["ids"][ref],d["ids"][q]).size)
    assert overlap==0
    p,A,B=core.partition(d,ref,q)
    original=core.nearest
    counts=[]
    def checked_nearest(X,Y,k):
        idx,dist=original(X,Y,k)
        counts.append(int(np.sum(d["ids"][ref][idx]==d["ids"][q,None])))
        return idx,dist
    core.nearest=checked_nearest
    try:
        z,diag=core.query_bank(A,B,yref,k,specs,False)
    finally:
        core.nearest=original
    assert counts and sum(counts)==0
    log.append(dict(**ctx,n_reference=len(ref),n_query=len(q),id_overlap=overlap,self_matches=sum(counts)))
    return p,A,B,z

def audited_build(d,ref,q,specs,seed,log,ctx):
    le,y=core.fold_labels(d,ref); k=len(le.classes_)
    ztr={key:np.empty((len(ref),k),np.float32) for key in specs}
    seen=np.zeros(len(ref),int)
    for c,(r,s) in enumerate(core.label_independent_cf(d,ref,seed)):
        _,_,_,sub=audited_bank(d,ref[r],ref[s],y[r],k,specs,log,dict(ctx,stage="crossfit",cf=c))
        for key in specs: ztr[key][s]=sub[key]
        seen[s]+=1
    assert np.all(seen==1)
    p,A,B,zq=audited_bank(d,ref,q,y,k,specs,log,dict(ctx,stage="query",cf=-1))
    return dict(A=A,B=B,y=y,le=le,p=p,ztr=ztr,zq=zq)

def fit(P,clf,key,spec):
    if key=="X": X,T=P["A"],P["B"]
    else:
        lam=spec[key][0]["lam"]
        X,T=core.hybrid(P["A"],P["ztr"][key],lam),core.hybrid(P["B"],P["zq"][key],lam)
    model=core.classifier(clf,len(P["le"].classes_),P["A"])
    with threadpool_limits(limits=core.JOBS):
        model.fit(X,P["y"]); pred=model.predict(T)
    return model,np.asarray(pred,dtype=int)

def run_pipeline(d, name, i, tr, te, splits, log, trial, models):
    specs=core.bank_specs(); scores={(c,k):[] for c in models for k in specs}
    for j,(a,b) in enumerate(splits):
        P=audited_build(d,a,b,specs,1042+10*i+j,log,dict(dataset=name,fold=i,trial=trial,inner=j))
        target=P["le"].transform(d["y"][b]); labels=np.arange(len(P["le"].classes_))
        for clf in models:
            for key in specs:
                _,p=fit(P,clf,key,specs)
                scores[clf,key].append(f1_score(target,p,labels=labels,average="macro",zero_division=0))
    table=pd.DataFrame([dict(classifier=c,arm=k,macro_f1=v) for (c,k),values in scores.items() for v in values]).groupby(["classifier","arm"]).macro_f1.mean()
    selected={clf:{prefix:max([prefix+"_"+c["id"] for c in core.GRID],key=lambda k:float(table[clf,k])) for prefix in ("L","D")} for clf in models}
    # Independent selections D; matched Hdist uses the H configuration, not the D optimum.
    keys={k for a in selected.values() for k in a.values()}|{"D_"+a["L"].split("_")[1] for a in selected.values()}
    spec={k:specs[k] for k in specs if k in keys}
    P=audited_build(d,tr,te,spec,2042+i,log,dict(dataset=name,fold=i,trial=trial,inner=-1))
    preds={}; model_hash={}
    for clf,sel in selected.items():
        for arm,key in zip(ARMS,("X",sel["D"],sel["L"],"D_"+sel["L"].split("_")[1])):
            obj,p=fit(P,clf,key,spec)
            preds[clf,arm]=p
            # Serialization equality is an additional diagnostic, not a universal equivalence test.
            model_hash[clf,arm]=hashlib.sha256(pickle.dumps(obj,protocol=5)).hexdigest()
    return selected,P,preds,model_hash,scores

def mixed_cases(d, name, i, tr, te, P, pred, sel, models):
    # All eligible queries are enumerated; select lowest raw ID per predefined category *after* prediction.
    # Report outcome-based examples as diagnostic, not independent evidence.
    if "SVM" not in models:return [],[],[]
    key=sel["SVM"]["L"]; cfg=next(c for c in core.GRID if c["id"]==key.split("_")[1])
    dy=pred["SVM","Hdist"]; hy=pred["SVM","H"]; x=pred["SVM","X"]; tuned=pred["SVM","D"]
    target=P["le"].transform(d["y"][te]); model=core.CoverGamma().fit(P["A"])
    G,Q=model.transform(P["A"]),model.transform(P["B"])
    idx,D=core.nearest(P["A"],P["B"],cfg["k"]); labels=P["y"][idx]
    mixed=np.any(labels!=labels[:,0:1],axis=1)
    cats={"fuzzy_helps":(hy==target)&(dy!=target),"fuzzy_hurts":(hy!=target)&(dy==target),"both_correct":(hy==target)&(dy==target),"both_wrong":(hy!=target)&(dy!=target)}
    candidates=[]; neighbors=[]; supports=[]
    counts=np.bincount(P["y"],minlength=len(P["le"].classes_))
    for category,condition in cats.items():
        positions=np.flatnonzero(condition & mixed)
        if not len(positions):
            candidates.append(dict(dataset=name,fold=i,category=category,eligible=0,query_id=None))
            continue
        j=int(positions[np.argmin(d["ids"][te][positions])]); ids=idx[j:j+1]; dist=D[j:j+1]
        rel=core.cover_local(Q[j:j+1],G,ids,cfg["beta"])[0]
        wD=np.exp(-dist[0]/(2*max(dist[0,-1],1e-12))); raw=wD*rel; fallback=bool(raw.sum()<=1e-30); wF=wD if fallback else raw
        zD=core.normalized_support(wD[None,:],labels[j:j+1],counts,cfg["rho"])[0]
        zF=core.normalized_support(wF[None,:],labels[j:j+1],counts,cfg["rho"])[0]
        assert np.allclose(zD,P["zq"]["D_"+cfg["id"]][j],atol=TOL) and np.allclose(zF,P["zq"][key][j],atol=TOL)
        qid=int(d["ids"][te[j]]); classes=P["le"].classes_; base=dict(dataset=name,fold=i,category=category,query_id=qid)
        candidates.append(dict(**base,eligible=len(positions),true_label=str(classes[target[j]]),X=str(classes[x[j]]),D=str(classes[tuned[j]]),Hdist=str(classes[dy[j]]),H=str(classes[hy[j]]),config=key,fallback=fallback))
        for rank,r in enumerate(ids[0]):
            neighbors.append(dict(**base,rank=rank+1,reference_id=int(d["ids"][tr[r]]),label=str(classes[labels[j,rank]]),distance2=float(dist[0,rank]),N_beta=float(rel[rank]),wD=float(wD[rank]),wF_raw=float(raw[rank]),wF=float(wF[rank])))
        for c,label in enumerate(classes):
            denom=max(counts[c],1)**cfg["rho"]; mask=labels[j]==c
            supports.append(dict(**base,label=str(label),reference_count=int(counts[c]),u_D=float(wD[mask].sum()/denom),u_F=float(wF[mask].sum()/denom),Z_D=float(zD[c]),Z_F=float(zF[c])))
    return candidates,neighbors,supports

def audit_fold(d,name,i,tr,te,inner,models,smoke,archive,selected_archive):
    log=[]
    orig,P,pred,h1,score1=run_pipeline(d,name,i,tr,te,inner,log,"original",models)
    altered=dict(d,y=d["y"].copy())
    # Change all held-out labels to next label; fixed stratified partitions must never be regenerated.
    vocab=np.unique(d["y"]); offset=(np.searchsorted(vocab,d["y"][te])+1)%len(vocab)
    altered["y"][te]=vocab[offset]; assert np.all(altered["y"][te]!=d["y"][te])
    alt,B,pred2,h2,score2=run_pipeline(altered,name,i,tr,te,inner,log,"perturbed",models)
    dz=max(float(np.max(abs(P["zq"][k]-B["zq"][k]))) for k in P["zq"]) if P["zq"].keys()==B["zq"].keys() else None
    dt=max(float(np.max(abs(P["ztr"][k]-B["ztr"][k]))) for k in P["ztr"]) if P["ztr"].keys()==B["ztr"].keys() else None
    score_delta=max(abs(np.array(score1[k])-np.array(score2[k])).max() for k in score1)
    target=P["le"].transform(d["y"][te]); labels=P["le"].classes_
    checks=[]; metrics=[]; oof=[]; cm=[]
    for (clf,arm),p in pred.items():
        changed=int(np.sum(p!=pred2[clf,arm]))
        checks.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,n_test=len(te),labels_changed=len(te),n_reference=len(tr),selected_equal=orig==alt,max_abs_Z_test=dz,max_abs_Z_train=dt,max_abs_inner_score_delta=float(score_delta),original_features_equal=bool(np.array_equal(P["A"],B["A"]) and np.array_equal(P["B"],B["B"])),predictions_changed=changed,serialized_model_equal=h1[clf,arm]==h2[clf,arm]))
        f1=f1_score(target,p,labels=np.arange(len(labels)),average="macro",zero_division=0)
        archived_arm={"X":"X","D":"H_distance","H":"H_local","Hdist":"H_distance_matched"}[arm]
        old=archive.query("dataset==@name and fold==@i and classifier==@clf and arm==@archived_arm") if not smoke else pd.DataFrame()
        old_selection=selected_archive.query("dataset==@name and fold==@i and classifier==@clf") if not smoke else pd.DataFrame()
        match_selection=None if old_selection.empty else bool(orig[clf]["L"]==old_selection.iloc[0].local and orig[clf]["D"]==old_selection.iloc[0].distance)
        metrics.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,chosen=orig[clf],accuracy=float(accuracy_score(target,p)),balanced_accuracy=float(balanced_accuracy_score(target,p)),macro_f1=float(f1),archived_macro_f1=None if old.empty else float(old.iloc[0].macro_f1),archive_selection_equal=match_selection))
        for rid,a,b in zip(d["ids"][te],target,p):
            oof.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,row_id=int(rid),true_label=str(labels[a]),prediction=str(labels[b])))
        mat=confusion_matrix(target,p,labels=np.arange(len(labels)))
        for a,l in enumerate(labels):
            for b,r in enumerate(labels):cm.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,true_label=str(l),predicted_label=str(r),count=int(mat[a,b])))
    cases,neighbors,supports=mixed_cases(d,name,i,tr,te,P,pred,orig,models)
    passed=all(c["selected_equal"] and c["original_features_equal"] and c["max_abs_Z_test"] is not None and c["max_abs_Z_test"]<=TOL and c["max_abs_Z_train"]<=TOL and c["max_abs_inner_score_delta"]<=TOL and c["predictions_changed"]==0 for c in checks)
    # Serialization mismatch is recorded explicitly; do not substitute a prediction equality claim for a model hash pass.
    return dict(passed=passed,call_audit=log,invariance=checks,metrics=metrics,oof=oof,confusion=cm,cases=cases,neighbors=neighbors,supports=supports)

def export(out):
    results=sorted((out/"folds").glob("*.json"))
    if not results:return
    keys=("call_audit","invariance","metrics","oof","confusion","cases","neighbors","supports")
    passed=[]
    for k in keys:
        dest=out/(k+".csv"); temp=dest.with_suffix(".tmp")
        temp.unlink(missing_ok=True)
        # Some case categories have no eligible query. Union optional columns explicitly.
        cols=None
        if k=="cases":
            cols=["dataset","fold","category","eligible","query_id","true_label","X","D","Hdist","H","config","fallback"]
        for path in results:
            block=json.loads(path.read_text())["result"]
            if k=="call_audit":passed.append(block["passed"])
            frame=pd.DataFrame(block[k])
            if frame.empty:continue
            if cols is not None:frame=frame.reindex(columns=cols)
            frame.to_csv(temp,mode="a",index=False,header=not temp.exists())
        if not temp.exists():temp.write_text("")
        temp.replace(dest)
    cm=pd.read_csv(out/"confusion.csv",dtype={"true_label":str,"predicted_label":str})
    pooled=cm.groupby(["dataset","classifier","arm","true_label","predicted_label"],as_index=False)["count"].sum()
    pooled.to_csv(out/"confusion_pooled.csv",index=False)
    (out/"status.json").write_text(json.dumps({"completed_folds":len(results),"all_invariance_passed":all(passed),"note":"Check archive agreement and model serialization separately. Partial runs are not full evidence."},indent=2))

def package_version(package):
    try: return version(package)
    except PackageNotFoundError: return None

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--datasets",nargs="+",default=NAMES,choices=NAMES)
    parser.add_argument("--models",nargs="+",default=list(MODELS),choices=MODELS)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--out",default="new_audit")
    args=parser.parse_args()
    if args.smoke:
        core.SMOKE=True; core.CF_FOLDS=2; core.ANCHORS=8; core.BLOCK=16
    out=Path(args.out); (out/"folds").mkdir(parents=True,exist_ok=True)
    env=dict(python=sys.version,platform=platform.platform(),packages={p:package_version(p) for p in ["numpy","pandas","scipy","scikit-learn","xgboost","threadpoolctl"]},smoke=args.smoke,models=args.models,code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/"frozen_core.py"]})
    meta=out/"environment.json"
    if meta.exists():assert json.loads(meta.read_text())==env, "Use a separate output directory for changed environments/settings"
    else:meta.write_text(json.dumps(env,indent=2))
    outer=pd.read_csv(ROOT/"data/fold_assignments.csv"); inner=pd.read_csv(ROOT/"data/inner_assignments.csv")
    archive=pd.read_csv(ROOT/"data/archived_fold_scores.csv"); selected=pd.read_csv(ROOT/"data/selections.csv")
    datasets=["synthetic_smoke"] if args.smoke else args.datasets
    for name in datasets:
        d,plan=load_data(name,args.smoke,outer)
        for i,(tr,te) in enumerate(plan):
            path=out/"folds"/f"{name}_{i}.json"
            if path.exists():continue
            splits=inner_splits(d,name,i,tr,inner,args.smoke)
            result=audit_fold(d,name,i,tr,te,splits,args.models,args.smoke,archive,selected)
            tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(dict(dataset=name,fold=i,result=result),allow_nan=False));tmp.replace(path)
            print(name,i,"invariance",result["passed"],flush=True)
    export(out)

if __name__=="__main__":main()
