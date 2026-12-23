"""Summarize a completed or partial independent replay; never merge with archival results."""
from pathlib import Path
import argparse
from itertools import product
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata

def paired(d):
    d=np.asarray(d); a=d[abs(d)>1e-12]; r=rankdata(abs(a))
    wp=r[a>0].sum(); wm=r[a<0].sum(); total=r.sum(); w=min(wp,wm)
    null=np.array([sum(x*s for x,s in zip(r,b)) for b in product([0,1],repeat=len(r))])
    p=float(np.mean(np.minimum(null,total-null)<=w+1e-12))
    ci=np.percentile(np.random.default_rng(42).choice(d,(10000,len(d)),replace=True).mean(1)*100,[2.5,97.5])
    return dict(n=len(d),mean_pp=100*d.mean(),median_pp=100*np.median(d),wins=int((d>1e-12).sum()),ties=int((abs(d)<=1e-12).sum()),losses=int((d< -1e-12).sum()),W=w,p=p,rb=(wp-wm)/total if total else 0,ci_low=ci[0],ci_high=ci[1])

def main():
    p=argparse.ArgumentParser();p.add_argument("run_dir");args=p.parse_args(); root=Path(args.run_dir)
    m=pd.read_csv(root/"metrics.csv"); c=pd.read_csv(root/"invariance.csv"); q=pd.read_csv(root/"call_audit.csv")
    delta=m.assign(abs_F1_difference=(m.macro_f1-m.archived_macro_f1).abs())
    delta.to_csv(root/"archive_comparison.csv",index=False)
    print("Recorded calls:",len(q),"ID overlaps:",q.id_overlap.sum(),"self matches:",q.self_matches.sum())
    print("Invariance rows:",len(c),"changed predictions:",c.predictions_changed.sum(),"model serialization mismatches:",(~c.serialized_model_equal).sum())
    print("Maximum absolute archived macro-F1 difference:",delta.abs_F1_difference.max())
    full=m.groupby(["dataset","classifier","arm"]).fold.nunique()
    if len(full)==12*4*4 and (full==5).all() and m.dataset.nunique()==12 and m.classifier.nunique()==4:
        x=m.groupby(["dataset","classifier","arm"]).macro_f1.mean().unstack()
        out=pd.DataFrame([dict(classifier=clf,**paired(x.xs(clf,level="classifier").H-x.xs(clf,level="classifier").Hdist)) for clf in ["SVM","kNN","RF","XGB"]])
        order=np.argsort(out.p.to_numpy());adj=np.empty(len(out));adj[order]=np.minimum(1,np.maximum.accumulate(out.p.to_numpy()[order]*(len(out)-np.arange(len(out)))));out["p_holm"]=adj
        out.to_csv(root/"new_matched_fuzzy_summary.csv",index=False)
    else:print("Partial replay: full four-classifier statistical family not calculated.")
    try:
        cases=pd.read_csv(root/"cases.csv"); supports=pd.read_csv(root/"supports.csv",dtype={"label":str})
    except pd.errors.EmptyDataError:return
    if cases.empty or supports.empty:return
    available=cases.dropna(subset=["query_id"]).sort_values("query_id")
    chosen=available.groupby(["dataset","category"],as_index=False).first()
    chosen.to_csv(root/"case_selection.csv",index=False)
    figs=root/"figures";figs.mkdir(exist_ok=True)
    for c in chosen.itertuples():
        s=supports[(supports.dataset==c.dataset)&(supports.query_id==c.query_id)&(supports.category==c.category)]
        x=np.arange(len(s));fig,ax=plt.subplots(figsize=(6,3.4))
        ax.bar(x-.18,s.Z_D,.36,label="Distance-only (matched)",color="#9ba7bb")
        ax.bar(x+.18,s.Z_F,.36,label="Fuzzy-weighted",color="#176b87")
        ax.set_xticks(x,s.label);ax.set_xlabel("Training class");ax.set_ylabel("Normalized class support (not posterior)")
        ax.set_title(f"{c.dataset}: query {int(c.query_id)} ({c.category})");ax.legend(fontsize=8);fig.tight_layout()
        fig.savefig(figs/f"{c.dataset}_{c.category}.pdf");plt.close(fig)
if __name__=="__main__":main()
