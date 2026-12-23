"""Compare completed full fresh audit to the archived audit, without retraining."""
import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--package",type=Path,required=True)
p.add_argument("--run",type=Path,required=True)
p.add_argument("--dataset",default="wine")
a=p.parse_args()
r=a.run; d=a.dataset
keys=["dataset","fold","classifier","arm"]
m=pd.read_csv(r/"metrics.csv")
old=pd.read_csv(a.package/"records/verified/metrics.csv")
old=old[old.dataset.eq(d)]
assert len(m)==len(old)==80
c=m.merge(old,on=keys,validate="one_to_one",suffixes=("_new","_archive"))
for metric in ["accuracy","balanced_accuracy","macro_f1"]:
    c[metric+"_delta"]=c[metric+"_new"]-c[metric+"_archive"]
n=pd.read_csv(r/"oof.csv",dtype={"true_label":str,"prediction":str})
for path in (a.package/"records/replay_backups").glob("*.zip"):
    with zipfile.ZipFile(path) as z:
        if f"audit_full/folds/{d}_0.json" in z.namelist():
            with z.open("audit_full/oof.csv") as fh:
                o=pd.read_csv(fh,dtype={"true_label":str,"prediction":str})
            o=o[o.dataset.eq(d)]
            break
j=n.merge(o,on=keys+["row_id"],validate="one_to_one",suffixes=("_new","_archive"))
assert len(j)==len(n)==len(o) and j.true_label_new.eq(j.true_label_archive).all()
j["prediction_changed"]=j.prediction_new.ne(j.prediction_archive)
g=j.groupby(keys,as_index=False).agg(prediction_differences=("prediction_changed","sum"),n_test=("prediction_changed","size"))
c=c.merge(g,on=keys,validate="one_to_one")
c.to_csv(r/"fold_comparison.csv",index=False)
metrics=["macro_f1_archive","macro_f1_new","macro_f1_delta","prediction_differences","n_test"]
agg={k:"mean" if "macro_f1" in k else "sum" for k in metrics}
c.groupby(["dataset","classifier","arm"],as_index=False)[metrics].agg(agg).to_csv(r/"dataset_comparison.csv",index=False)
sel=c.groupby(["dataset","fold","classifier"],as_index=False).archive_selection_equal_new.first()
sel.to_csv(r/"selection_comparison.csv",index=False)
inv=pd.read_csv(r/"invariance.csv")
calls=pd.read_csv(r/"call_audit.csv")
report={"dataset":d,"completed_folds":int(c.fold.nunique()),"metric_rows":len(c),"n_predictions":len(j),
        "n_prediction_differences":int(j.prediction_changed.sum()),
        "n_fold_classifier_selections":len(sel),"n_selection_matches":int(sel.archive_selection_equal_new.sum()),
        "matching_macro_f1":int(c.macro_f1_delta.abs().le(1e-12).sum()),
        "max_abs_macro_f1":float(c.macro_f1_delta.abs().max()),
        "max_abs_accuracy":float(c.accuracy_delta.abs().max()),
        "max_abs_balanced_accuracy":float(c.balanced_accuracy_delta.abs().max()),
        "invariance_checks":len(inv),"all_label_invariance_passed":bool(inv.predictions_changed.eq(0).all() and inv.selected_equal.all() and inv.original_features_equal.all() and inv.max_abs_Z_test.le(1e-7).all() and inv.max_abs_Z_train.le(1e-7).all() and inv.max_abs_inner_score_delta.le(1e-7).all()),
        "feature_calls":len(calls),"no_overlap_or_self":bool(calls.id_overlap.eq(0).all() and calls.self_matches.eq(0).all()),
        "serialized_model_equal":int(inv.serialized_model_equal.sum()),
        "note":"Fresh full nested-CV and label perturbation. No old models reused."}
(r/"comparison_summary.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
