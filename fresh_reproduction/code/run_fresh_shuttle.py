"""Fresh nested-CV replay of a retained dataset, no archive fitting or label perturbation.
Use the existing frozen implementation. Archive comparisons are performed after fitting.
Supports concurrent independent outer folds; no scientific parameters are changed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import distributions, version
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits


def json_safe(value):
    # XGBoost uses a floating NaN as its default missing-value sentinel.
    # Encode non-finite estimator metadata explicitly; never change the fitted model.
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return str(value)
    return value


def run_fold(package, name, i, out):
    sys.path.insert(0, str(Path(package)/"code"))
    import run_audit as audit
    import frozen_core as core

    outer = pd.read_csv(audit.ROOT/"data/fold_assignments.csv")
    inner = pd.read_csv(audit.ROOT/"data/inner_assignments.csv")
    d, plan = audit.load_data(name, False, outer)
    tr, te = plan[i]
    splits = audit.inner_splits(d, name, i, tr, inner, False)
    logs, params, outer_scores = [], [], []
    original_build, original_fit = audit.audited_build, audit.fit
    context = {}

    def build(*args, **kwargs):
        ctx = kwargs.get("ctx", args[6] if len(args)>6 else {})
        context.clear()
        context.update(ctx)
        return original_build(*args, **kwargs)

    def fit(P, clf, key, spec):
        started = time.perf_counter()
        model, pred = original_fit(P, clf, key, spec)
        configuration = None if key == "X" else spec[key][0]
        params.append(dict(context, classifier=clf, candidate=key, configuration=configuration,
                           class_vocabulary=P["le"].classes_.tolist(),
                           estimator_parameters=json_safe(model.get_params(deep=False)),
                           training_features_shape=list(P["A"].shape),
                           fit_and_predict_s=time.perf_counter()-started))
        if context.get("inner") == -1:
            T = P["B"] if key=="X" else core.hybrid(P["B"],P["zq"][key],configuration["lam"])
            score = None
            if len(P["le"].classes_) == 2:
                with threadpool_limits(limits=core.JOBS):
                    score = (model.decision_function(T) if hasattr(model,"decision_function")
                             else model.predict_proba(T)[:,1]).tolist()
            outer_scores.append((clf, key, score))
        return model,pred

    audit.audited_build, audit.fit = build,fit
    started=time.perf_counter()
    try:
        selected, P, pred, h, scores = audit.run_pipeline(d,name,i,tr,te,splits,logs,"fresh",audit.MODELS)
    finally:
        audit.audited_build, audit.fit = original_build,original_fit
    target=P["le"].transform(d["y"][te])
    labels=P["le"].classes_
    metrics, oof, selection, inner_scores=[], [], [], []
    for clf,sel in selected.items():
        selection.append(dict(dataset=name,fold=i,classifier=clf,local=sel["L"],distance=sel["D"]))
    for (clf,key),values in scores.items():
        for j,v in enumerate(values):
            inner_scores.append(dict(dataset=name,fold=i,inner_fold=j,classifier=clf,candidate=key,macro_f1=v))
    assert len(outer_scores)==len(pred)
    for ((clf, arm), p), (score_clf, candidate, score) in zip(pred.items(),outer_scores):
        assert clf==score_clf
        metrics.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,candidate=candidate,
                            accuracy=accuracy_score(target,p),balanced_accuracy=balanced_accuracy_score(target,p),
                            macro_f1=f1_score(target,p,labels=np.arange(len(labels)),average="macro",zero_division=0),
                            roc_auc=None if score is None else roc_auc_score(target,score)))
        for j,(rid,t,prediction) in enumerate(zip(d["ids"][te], target,p)):
            oof.append(dict(dataset=name,fold=i,classifier=clf,arm=arm,row_id=int(rid),
                            true_label=str(labels[t]),prediction=str(labels[prediction]),
                            score=None if score is None else score[j]))
    assert all(x["id_overlap"]==0 and x["self_matches"]==0 for x in logs)
    payload=dict(dataset=name,fold=i,metrics=metrics,oof=oof,selections=selection,inner_scores=inner_scores,
                 model_parameters=params,call_audit=logs,model_sha256={f"{k[0]}/{k[1]}":v for k,v in h.items()},
                 elapsed_s=time.perf_counter()-started)
    path=Path(out)/"folds"/f"{name}_{i}.json"
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,default=str,allow_nan=False))
    temp.replace(path)
    return name,i,payload["elapsed_s"]


def summarize(package,out,name):
    package,out=Path(package),Path(out)
    files=sorted((out/"folds").glob(f"{name}_*.json"))
    data=[json.loads(p.read_text()) for p in files]
    if not data:
        raise RuntimeError("No completed fold")
    fields=("metrics","oof","selections","inner_scores","call_audit")
    tables={}
    for key in fields:
        tables[key]=pd.DataFrame([row for fold in data for row in fold[key]])
        tables[key].to_csv(out/f"{key}.csv",index=False)
    with (out/"model_parameters.jsonl").open("w") as f:
        for fold in data:
            for row in fold["model_parameters"]:
                f.write(json.dumps(row,default=str)+"\n")
    archive=pd.read_csv(package/"records/verified/metrics.csv")
    archive=archive[archive.dataset.eq(name)].copy()
    keys=["dataset","fold","classifier","arm"]
    metrics=tables["metrics"].merge(archive[keys+["accuracy","balanced_accuracy","macro_f1"]],on=keys,validate="one_to_one",suffixes=("_new","_archive"))
    for m in ("accuracy","balanced_accuracy","macro_f1"):
        metrics[m+"_delta"]=metrics[m+"_new"]-metrics[m+"_archive"]
    # The archived audit also records selected configuration labels and actual OOF predictions.
    oof_archive=[]
    for zpath in (package/"records/replay_backups").glob("*.zip"):
        with zipfile.ZipFile(zpath) as z:
            if f"audit_full/folds/{name}_0.json" not in z.namelist(): continue
            with z.open("audit_full/oof.csv") as f:
                df=pd.read_csv(f,dtype={"true_label":str,"prediction":str})
            oof_archive.append(df[df.dataset.eq(name)])
    old=pd.concat(oof_archive,ignore_index=True)
    nu=tables["oof"].merge(old,on=keys+["row_id"],validate="one_to_one",suffixes=("_new","_archive"))
    assert len(nu)==len(tables["oof"]) and (nu.true_label_new==nu.true_label_archive).all()
    nu["prediction_changed"]=nu.prediction_new.ne(nu.prediction_archive)
    comp=nu.groupby(keys,as_index=False).agg(prediction_differences=("prediction_changed","sum"),n_test=("prediction_changed","size"))
    metrics=metrics.merge(comp,on=keys,validate="one_to_one")
    archived_sel=pd.read_csv(package/"code/data/selections.csv")
    sel=tables["selections"].merge(archived_sel[["dataset","fold","classifier","local","distance"]],on=["dataset","fold","classifier"],validate="one_to_one",suffixes=("_new","_archive"))
    sel["selected_equal"]=(sel.local_new==sel.local_archive)&(sel.distance_new==sel.distance_archive)
    sel.to_csv(out/"selection_comparison.csv",index=False)
    metrics.to_csv(out/"fold_comparison.csv",index=False)
    cols=["macro_f1_archive","macro_f1_new","macro_f1_delta","prediction_differences","n_test"]
    summary=metrics.groupby(["dataset","classifier","arm"],as_index=False)[cols].agg({"macro_f1_archive":"mean","macro_f1_new":"mean","macro_f1_delta":"mean","prediction_differences":"sum","n_test":"sum"})
    summary.to_csv(out/"dataset_comparison.csv",index=False)
    report=dict(dataset=name,completed_folds=len(files),n_predictions=len(nu),
                n_prediction_differences=int(nu.prediction_changed.sum()),
                n_fold_classifier_selections=len(sel),
                n_selection_matches=int(sel.selected_equal.sum()),
                metric_rows=len(metrics),
                matching_macro_f1=int(metrics.macro_f1_delta.abs().le(1e-12).sum()),
                max_abs_macro_f1=float(metrics.macro_f1_delta.abs().max()),
                max_abs_accuracy=float(metrics.accuracy_delta.abs().max()),
                max_abs_balanced_accuracy=float(metrics.balanced_accuracy_delta.abs().max()),
                feature_calls=len(tables["call_audit"]),
                elapsed_per_fold_seconds={str(f["fold"]):f["elapsed_s"] for f in data},
                note="Fresh fit on fixed original folds. Only one trial; no new label-perturbation run. No old fitted models used.")
    (out/"comparison_summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--dataset",choices=["wine","adult","shuttle"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--summarize-only",action="store_true")
    args=p.parse_args()
    package,out=args.package.resolve(),args.out.resolve()
    out.mkdir(parents=True,exist_ok=True); (out/"folds").mkdir(exist_ok=True)
    if not args.summarize_only:
        env=dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),
                 cpu_count=os.cpu_count(),workers=args.workers,
                 packages={dist.metadata["Name"]:dist.version for dist in distributions()},
                 source_sha256={fn:hashlib.sha256((package/"code"/fn).read_bytes()).hexdigest() for fn in ("frozen_core.py","run_audit.py")},
                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        envpath=out/"environment.json"
        if envpath.exists(): assert json.loads(envpath.read_text())==env
        else:envpath.write_text(json.dumps(env,indent=2))
        pending=[i for i in range(5) if not (out/"folds"/f"{args.dataset}_{i}.json").exists()]
        print("Fresh folds:",pending,flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            tasks=[ex.submit(run_fold,package,args.dataset,i,out) for i in pending]
            for f in as_completed(tasks):
                name,i,elapsed=f.result()
                print(f"{name} fold {i}: freshly fitted four classifiers, four arms, {elapsed:.1f} s",flush=True)
    summarize(package,out,args.dataset)


if __name__=="__main__":
    main()
