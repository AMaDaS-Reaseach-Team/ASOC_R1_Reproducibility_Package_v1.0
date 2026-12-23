"""Export reproducible sample/outer/inner/cross-fitting IDs; optional raw-loader verification."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, fetch_covtype, load_wine, load_breast_cancer
from sklearn.model_selection import StratifiedKFold, KFold, GroupKFold, StratifiedGroupKFold

ROOT=Path(__file__).resolve().parents[1]
INFO=json.loads((ROOT/"code/data/dataset_specs.json").read_text())
LOADERS={f.__name__:f for f in (load_wine,load_breast_cancer,fetch_covtype)}


def stratified_ids(y, cap, seed):
    # Original constrained proportional quota: reserve two per class.
    cap=min(int(cap),len(y))
    if cap==len(y):
        return np.arange(len(y),dtype=int)
    labels,counts=np.unique(y,return_counts=True)
    if counts.min()<2 or cap<2*len(labels):
        raise ValueError("Cannot retain two per class")
    rest=counts-2
    target=(cap-2*len(labels))*rest/rest.sum()
    q=2+np.floor(target).astype(int)
    remain=cap-int(q.sum())
    for j in np.argsort(-(target-np.floor(target)),kind="stable"):
        if remain and q[j]<counts[j]:
            q[j]+=1
            remain-=1
    assert remain==0 and q.sum()==cap and np.all(q<=counts)
    rng=np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y==c),int(a),replace=False) for c,a in zip(labels,q)]))


def raw(name):
    s=INFO["specs"][name]
    oid=s["openml_id"]
    b=LOADERS[s["source"]["identifier"]](as_frame=True) if oid is None else fetch_openml(data_id=int(oid),as_frame=True)
    if oid is not None:
        assert int(b.details["id"])==int(oid) and int(b.details["version"])==int(s["openml_version"])
        assert b.details.get("md5_checksum")==s["source_md5"] if s["source_md5"] else True
    X=pd.DataFrame(b.data).reset_index(drop=True)
    X.columns=X.columns.map(str)
    y0=pd.Series(np.asarray(b.target).ravel())
    assert not y0.isna().any()
    y=y0.astype(str).to_numpy()
    assert (len(X),X.shape[1],len(set(y)))==(s["n"],s["d"],s["classes"])
    assert sorted(set(y))==s["label_values"]
    assert not X.columns.duplicated().any() and set(X.columns)==set(s["categorical_columns"]+s["numerical_columns"])
    for c in s["categorical_columns"]:
        X[c]=X[c].astype(object).replace("?",np.nan)
    return X,y


def table_hash(X,y):
    return hashlib.sha256(pd.util.hash_pandas_object(X,index=False).to_numpy(dtype="<u8").tobytes()+
                          pd.util.hash_pandas_object(pd.Series(y),index=False).to_numpy(dtype="<u8").tobytes()).hexdigest()


def check_raw(name, seed, o, i, grouped, identity):
    X,y=raw(name)
    ids=stratified_ids(y,20000,seed)
    assert np.array_equal(ids,o.row_id.to_numpy()), "Sample IDs differ"
    sy=y[ids]
    sx=X.iloc[ids].reset_index(drop=True)
    h=table_hash(sx,sy)
    if identity is not None:
        assert h==identity["sample_hash"], "Sample hash differs"
    group=pd.util.hash_pandas_object(sx,index=False).to_numpy(dtype=np.uint64)
    if grouped:
        assert np.array_equal(group,o.group.to_numpy(dtype=np.uint64)), "Group hash differs"
    def split(y,g,n,seed):
        # Same class-presence and group constraints as the original notebook.
        for k in range(min(n,int(pd.Series(y).value_counts().min())),1,-1):
            splitter=StratifiedGroupKFold(k,shuffle=True,random_state=seed) if grouped else StratifiedKFold(k,shuffle=True,random_state=seed)
            pairs=list(splitter.split(np.zeros(len(y)),y,g if grouped else None))
            if all(set(y[a])==set(y[b])==set(y) and (not grouped or not np.intersect1d(g[a],g[b]).size) for a,b in pairs):
                return pairs
        raise ValueError("Cannot form valid folds")
    for f,(tr,te) in enumerate(split(sy,group,5,42)):
        assert np.array_equal(ids[te],o.row_id[o.test_fold.eq(f)].to_numpy()), "Outer fold differs"
        for j,(_,va) in enumerate(split(sy[tr],group[tr],3,142+f)):
            assert np.array_equal(ids[tr[va]],np.sort(i.query("outer_fold==@f and inner_fold==@j").row_id.to_numpy())), "Inner fold differs"
    print(name,seed,"raw sample, hash, regenerated outer and inner IDs PASS",flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"generated/splits")
    p.add_argument("--protocol",choices=["primary","repeated","grouped"],default="primary")
    p.add_argument("--datasets",nargs="+",choices=list(INFO["specs"]))
    p.add_argument("--verify-raw",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    grouped=a.protocol=="grouped"
    if grouped:
        o=pd.read_csv(ROOT/"records/phase1/grouped_outer_assignments.csv",dtype={"group":np.uint64}).rename(columns={"fold":"test_fold"}).assign(sample_seed=42)
        i=pd.read_csv(ROOT/"records/phase1/grouped_inner_assignments.csv",dtype={"group":np.uint64}).assign(sample_seed=42)
    elif a.protocol=="repeated":
        o=pd.read_csv(ROOT/"records/phase2/outer_assignments.csv")
        i=pd.read_csv(ROOT/"records/phase2/inner_assignments.csv")
    else:
        o=pd.read_csv(ROOT/"code/data/fold_assignments.csv").assign(sample_seed=42)
        i=pd.read_csv(ROOT/"code/data/inner_assignments.csv").assign(sample_seed=42)
    if a.datasets:
        if not set(a.datasets)<=set(o.dataset):
            raise ValueError("Dataset outside requested protocol")
        o=o[o.dataset.isin(a.datasets)]
        i=i[i.dataset.isin(a.datasets)]
    o=o.sort_values(["dataset","sample_seed","row_id"])
    assert not o.duplicated(["dataset","sample_seed","row_id"]).any()
    assert not i.duplicated(["dataset","sample_seed","outer_fold","row_id"]).any()
    p2=pd.read_csv(ROOT/"records/phase2/sample_identities.csv")
    o.to_csv(a.out/"outer_ids.csv.gz",index=False)
    i.to_csv(a.out/"inner_ids.csv.gz",index=False)
    o[["dataset","sample_seed","row_id"]].to_csv(a.out/"sample_ids.csv.gz",index=False)
    parts=[]
    for (name,seed),d in o.groupby(["dataset","sample_seed"]):
        ii=i[(i.dataset==name)&(i.sample_seed==seed)]
        if a.verify_raw:
            match=p2[(p2.dataset==name)&(p2.sample_seed==seed)]
            identity=match.iloc[0] if len(match) else None
            check_raw(name,seed,d,ii,grouped,identity)
        for f in sorted(d.test_fold.unique()):
            train=d[d.test_fold.ne(f)]
            within=ii[ii.outer_fold.eq(f)]
            assert set(train.row_id)==set(within.row_id)
            if grouped:
                assert not set(train.group)&set(d[d.test_fold.eq(f)].group)
            for j in [-1]+sorted(within.inner_fold.unique().tolist()):
                ref=train if j==-1 else train[~train.row_id.isin(within[within.inner_fold.eq(j)].row_id)]
                cf_seed=2042+f if j==-1 else 1042+10*f+j
                k=min(3,len(ref))
                if grouped:
                    groups=ref.group.to_numpy(dtype=np.uint64)
                    folds=GroupKFold(min(k,len(np.unique(groups)))).split(ref,groups=groups)
                else:
                    folds=KFold(k,shuffle=True,random_state=cf_seed).split(ref)
                cf=np.full(len(ref),-1)
                for t,(r,q) in enumerate(folds):
                    if grouped:
                        assert not np.intersect1d(groups[r],groups[q]).size
                    cf[q]=t
                assert (cf>=0).all()
                parts.append(pd.DataFrame(dict(dataset=name,sample_seed=seed,outer_fold=f,inner_fold=j,
                                               row_id=ref.row_id.to_numpy(),cf_fold=cf,seed=None if grouped else cf_seed)))
    cf=pd.concat(parts,ignore_index=True)
    cf.to_csv(a.out/"crossfit_query_ids.csv.gz",index=False)
    print("Exported",len(o),"sample IDs,",len(i),"inner IDs and",len(cf),"cross-fit query assignments.")
    print("For each (dataset, sample_seed, outer_fold, inner_fold), reference IDs are the complement of each cf_fold; inner_fold=-1 denotes full outer training.")
    print("Cross-fit IDs regenerated using the installed sklearn; use exact original environment for bitwise reproducibility.")


if __name__=="__main__":
    main()
