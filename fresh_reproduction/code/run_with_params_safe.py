"""Run the frozen audit with extra per-fit metadata, without changing fitting or scoring."""
from pathlib import Path
import json
import sys
import math
import run_audit as audit


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value

# Use a fresh output directory. Existing frozen checkpoints do not have this metadata.
original_build=audit.audited_build
original_fit=audit.fit
original_fold=audit.audit_fold
context={}
parameters=[]


def build(*args,**kwargs):
    ctx=kwargs.get("ctx",args[6] if len(args)>6 else {})
    context.clear()
    context.update(ctx)
    return original_build(*args,**kwargs)


def fit(P,clf,key,spec):
    model,pred=original_fit(P,clf,key,spec)
    cfg=None if key=="X" else spec[key][0]
    parameters.append(dict(context, classifier=clf, candidate=key, configuration=cfg,
                           class_vocabulary=P["le"].classes_.tolist(),
                           estimator_parameters=json_safe(model.get_params(deep=False)),
                           training_features_shape=list(P["A"].shape)))
    return model,pred


def fold(*args,**kwargs):
    parameters.clear()
    result=original_fold(*args,**kwargs)
    result["model_parameters"]=parameters.copy()
    return result


def main():
    audit.audited_build=build
    audit.fit=fit
    audit.audit_fold=fold
    audit.main()
    out=Path(sys.argv[sys.argv.index("--out")+1]) if "--out" in sys.argv else Path("new_audit")
    with (out/"model_parameters.jsonl").open("w") as f:
        for path in sorted((out/"folds").glob("*.json")):
            rows=json.loads(path.read_text())["result"].get("model_parameters")
            if rows is None:
                raise ValueError("Use a new output directory: missing extra per-fit parameters")
            for row in rows:
                f.write(json.dumps(row,default=str)+"\n")
    print("Saved per-fit estimator parameters and vocabularies to",out/"model_parameters.jsonl")


if __name__=="__main__":
    main()
