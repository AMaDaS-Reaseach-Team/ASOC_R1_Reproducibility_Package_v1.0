"""Numerical equivalence + retained-state inference smoke check on real Wine data."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
import frozen_core as core
import reference_state as api

b=load_wine(as_frame=True)
d=dict(X=b.data,y=b.target.astype(str).to_numpy(),cat=[])
a=pd.read_csv(Path(__file__).resolve().parent/"data/fold_assignments.csv")
a=a[a.dataset.eq("wine")].sort_values("row_id")
ref=np.flatnonzero(a.test_fold.to_numpy()!=0)
q=np.flatnonzero(a.test_fold.to_numpy()==0)
cfg=dict(core.GRID[2])
spec={"H":(cfg,"local")}
p=core.build_partition(d,ref,q,spec,2042)
s,z=api.build_train(d,ref,spec,2042)
B,Z=api.query_bank(s,d["X"].iloc[q],spec)
np.testing.assert_array_equal(s.X,p["A"])
np.testing.assert_array_equal(B,p["B"])
np.testing.assert_array_equal(z["H"],p["ztr"]["H"])
np.testing.assert_array_equal(Z["H"],p["zq"]["H"])
model=api.fit_selected(d,ref,cfg,"SVM",2042)
pred=api.predict(model,d["X"].iloc[q])
old=core.classifier("SVM",len(p["le"].classes_),p["A"])
old.fit(core.hybrid(p["A"],p["ztr"]["H"],cfg["lam"]),p["y"])
np.testing.assert_array_equal(pred,p["le"].inverse_transform(old.predict(core.hybrid(p["B"],p["zq"]["H"],cfg["lam"]))))
print("PASS: original/cross-fitted/query features and predictions are identical to frozen core on Wine outer fold 0.")
print("This is an interface equivalence test, not a serialization/reload test or a full benchmark rerun.")
