"""Recompute manuscript tables (tidy CSV) and figures from archived unrounded records.
No training takes place. Run verify_audit.py first to verify/recompute metrics from OOF.
"""
from argparse import ArgumentParser
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import rankdata, chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DS = ["wine", "heart-statlog", "breast", "vehicle", "segment", "page-blocks",
      "magic", "adult", "bank", "shuttle", "covertype", "mnist_784"]
CLF = ["SVM", "kNN", "RF", "XGB"]
METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc"]
PRIMARY = ["X", "H_distance", "H_Fuzzy_kNN", "H_GraphDiffusion", "H_local"]
EXTRA = ["PCA", "SVD", "AnchorSpectral", "GraphFeatures"]
BOOT = np.random.default_rng(42).integers(0, len(DS), (10000, len(DS)))
TOL = 1e-12


def paired(a, b):
    """Exact two-sided signed-rank null distribution, conditional on observed ranks."""
    d = np.asarray(a) - np.asarray(b)
    assert d.shape == (12,) and np.isfinite(d).all()
    nz = d[np.abs(d) > TOL]
    ranks = rankdata(np.abs(nz))
    wp = ranks[nz > 0].sum()
    wm = ranks[nz < 0].sum()
    w = min(wp, wm)
    total = wp + wm
    signs = np.asarray(list(product([0, 1], repeat=len(nz))), dtype=float)
    null = signs @ ranks
    p = float(np.mean(np.minimum(null, total - null) <= w + TOL))
    lo, hi = np.quantile(d[BOOT].mean(axis=1) * 100, [0.025, 0.975])
    return dict(n=len(d), n_nonzero=len(nz), delta_pp=d.mean()*100,
                wins=int((d > TOL).sum()), ties=int((np.abs(d) <= TOL).sum()),
                losses=int((d < -TOL).sum()), W=w, p=p,
                r_rb=(wp-wm)/total if total else 0., ci_low_pp=lo, ci_high_pp=hi)


def holm(frame):
    frame = frame.copy()
    p = frame.p.to_numpy()
    order = np.argsort(p, kind="stable")
    adj = np.empty(len(p))
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    frame["p_holm"] = adj
    return frame


def friedman(values):
    """Average ranks for near ties; apply the standard Friedman tie correction."""
    ranks = []
    tie_term = 0
    for row in values:
        order = np.argsort(-row, kind="stable")
        r = np.zeros(len(row))
        i = 0
        while i < len(row):
            j = i + 1
            while j < len(row) and abs(row[order[j]]-row[order[i]]) <= TOL:
                j += 1
            r[order[i:j]] = (i+1+j)/2
            tie_term += (j-i)**3-(j-i)
            i = j
        ranks.append(r)
    rr = np.asarray(ranks)
    n, k = rr.shape
    correction = 1-tie_term/(n*(k**3-k))
    statistic = (12/(n*k*(k+1))*(rr.sum(0)**2).sum()-3*n*(k+1))/correction if correction else 0.
    return statistic, chi2.sf(statistic, k-1), rr.mean(0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"generated")
    parser.add_argument("--audit", type=Path, default=ROOT/"records/verified",
                        help="Use freshly verified_audit output to derive matched fuzzy scores from predictions.")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    p1, p2 = ROOT/"records/phase1", ROOT/"records/phase2"

    def save(df, name):
        df.to_csv(out/(name+".csv"), index=False, float_format="%.17g")

    primary = pd.read_csv(p1/"primary_fold_scores.csv")
    assert len(primary) == 1200
    assert primary.groupby(["dataset","classifier","arm"]).size().eq(5).all()
    mean = primary.groupby(["dataset","classifier","arm"])[METRICS].mean()
    sd = primary.groupby(["dataset","classifier","arm"])[METRICS].std(ddof=1)
    save(mean.reset_index(), "primary_dataset_means_unit")
    save(sd.reset_index(), "primary_dataset_sd_unit")
    def arr(c, arm, metric, means=mean):
        return means.xs((c,arm), level=("classifier","arm"))[metric].reindex(DS).to_numpy()

    xh = mean.reset_index().query("arm in ['X','H_local']")
    f = xh.pivot(index=["dataset","classifier"], columns="arm", values="macro_f1").reindex(pd.MultiIndex.from_product([DS,CLF],names=["dataset","classifier"]))
    f = f * 100
    f["delta_pp"] = f.H_local - f.X
    save(f.reset_index(), "Table4_macro_F1_percent")
    save((f.groupby("classifier").mean()).reset_index(), "Table4_mean_percent")
    auc = xh.dropna(subset=["roc_auc"]).pivot(index=["dataset","classifier"],columns="arm",values="roc_auc")*100
    save(auc.reset_index(), "Table5_binary_AUC_percent")
    save((mean.groupby(["classifier","arm"]).mean()*100).reset_index(),"Table6_mean_percent")
    tests = []
    for arm in PRIMARY[:-1]:
        for m in METRICS[:3]:
            rows = [dict(first="H_local", comparator=arm, metric=m, classifier=c, **paired(arr(c,"H_local",m),arr(c,arm,m))) for c in CLF]
            tests.append(holm(pd.DataFrame(rows)))
    primary_tests = pd.concat(tests,ignore_index=True)
    save(primary_tests, "Table7_paired_statistics_all_metrics")
    fr, ranking = [], []
    for c in CLF:
        for m in METRICS[:3]:
            chi,p,r = friedman(np.column_stack([arr(c,a,m) for a in PRIMARY]))
            fr.append(dict(classifier=c,metric=m,n=12,df=4,chi2=chi,p=p))
            ranking.extend(dict(classifier=c,metric=m,arm=a,mean_rank=v) for a,v in zip(PRIMARY,r))
    save(pd.DataFrame(fr),"Friedman_primary")
    save(pd.DataFrame(ranking),"Ranks_primary")

    baselines = pd.read_csv(p2/"baselines.csv")
    base = baselines.groupby(["dataset","arm"])[METRICS].mean()
    bm = base.groupby("arm").mean()*100
    bm["delta_F_pp"] = 100*arr("SVM","H_local","macro_f1").mean()-bm.macro_f1
    save(bm.reset_index(),"Table8a_baselines_percent")
    more_tests, expanded, expanded_ranks = [], [], []
    for m in METRICS[:3]:
        result=[]
        for a in EXTRA:
            b=base.xs(a,level="arm")[m].reindex(DS).to_numpy()
            result.append(dict(metric=m,comparator=a,**paired(arr("SVM","H_local",m),b)))
        more_tests.append(holm(pd.DataFrame(result)))
        vectors=[arr("SVM",a,m) for a in PRIMARY]+[base.xs(a,level="arm")[m].reindex(DS).to_numpy() for a in EXTRA]
        chi,p,r=friedman(np.column_stack(vectors))
        expanded.append(dict(metric=m,df=8,chi2=chi,p=p))
        expanded_ranks.extend(dict(metric=m,arm=a,mean_rank=v) for a,v in zip(PRIMARY+EXTRA,r))
    save(pd.concat(more_tests),"Table8b_baseline_stats")
    save(pd.DataFrame(expanded),"Friedman_expanded_SVM")
    save(pd.DataFrame(expanded_ranks),"Ranks_expanded_SVM")

    # Matched Hdist for all four classifiers uses the verified replay, not the old two-classifier family.
    old = pd.read_csv(ROOT/"code/data/archived_fold_scores.csv")
    new = pd.read_csv(args.audit/"metrics.csv")
    new = new[new.arm.eq("Hdist")].assign(arm="H_distance_matched")
    components = pd.concat([old[old.arm.isin(["X","H_local","Z_local","H_no_beta","H_no_balance"])],new],ignore_index=True)
    cmean=components.groupby(["dataset","classifier","arm"])[METRICS[:3]].mean()
    save((cmean.groupby(["classifier","arm"]).mean()*100).reset_index(),"Table9a_component_percent")
    ct=[]
    for a,clfs in [("Z_local",CLF),("H_distance_matched",CLF),("H_no_beta",CLF[:2]),("H_no_balance",CLF[:2])]:
        for m in METRICS[:3]:
            ct.append(holm(pd.DataFrame([dict(comparator=a,classifier=c,metric=m,
                        **paired(arr(c,"H_local",m,cmean),arr(c,a,m,cmean))) for c in clfs])))
    save(pd.concat(ct),"Table9a_component_stats")
    loc=pd.read_csv(p1/"locality_fold_scores.csv").groupby(["dataset","classifier","arm"])[METRICS[:3]].mean()
    lr=[]
    for m in METRICS[:3]:
        rows=[]
        for c in CLF:
            l=arr(c,"H_matched_local",m,loc);g=arr(c,"H_matched_global",m,loc)
            rows.append(dict(metric=m,classifier=c,L_percent=l.mean()*100,G_percent=g.mean()*100,**paired(l,g)))
        lr.append(holm(pd.DataFrame(rows)))
    save(pd.concat(lr),"Table9b_locality")

    pur=pd.read_csv(p1/"purity_per_query.csv",dtype={"label":str},usecols=["dataset","fold","row_id","config","label","purity_distance","purity_fuzzy"])
    sel=primary[primary.arm.eq("H_local")][["dataset","fold","classifier","chosen"]].copy()
    sel["config"]=sel.chosen.str.split("_").str[-1]
    q=pur.merge(sel,on=["dataset","fold","config"],validate="many_to_many")
    pc=["purity_distance","purity_fuzzy"]
    pm=q.groupby(["dataset","classifier","label"])[pc].mean().groupby(["dataset","classifier"]).mean()
    pr=[]
    for c in CLF:
        v=pm.xs(c,level="classifier").reindex(DS)
        d=q[q.classifier.eq(c)].eval("purity_fuzzy-purity_distance")
        pr.append(dict(classifier=c,distance_percent=100*v.purity_distance.mean(),fuzzy_percent=100*v.purity_fuzzy.mean(),
                       pooled_delta_pp=100*d.mean(),query_up_percent=100*(d>TOL).mean(),query_down_percent=100*(d< -TOL).mean(),
                       **paired(v.purity_fuzzy,v.purity_distance)))
    save(holm(pd.DataFrame(pr)),"Table10a_purity")
    grouped=pd.read_csv(p1/"grouped_results.csv").groupby(["dataset","classifier","arm"]).macro_f1.mean()
    iid=mean.macro_f1
    gb=pd.concat([iid.rename("rowwise"),grouped.rename("grouped")],axis=1).dropna()*100
    save(gb.reset_index(),"Table10b_grouped_percent")
    controls=pd.read_csv(p2/"controls.csv")
    capped=["adult","bank","shuttle","covertype","mnist_784"]
    rep=controls[controls.dataset.isin(capped)].groupby(["dataset","sample_seed","classifier","arm"]).macro_f1.mean().groupby(["sample_seed","classifier","arm"]).mean()*100
    save(rep.rename("macro_f1_percent").reset_index(),"Table11_repeated_sampling")
    stage=pd.read_csv(p2/"profile_stage_totals.csv")
    # Do not pool sessions. Each dataset has one session in reported experiment.
    st=stage.query("n==20000 and kind=='local'").groupby(["dataset","session","stage"])[["seconds","peak_rss_mib"]].median()
    save(st.reset_index(),"Table12_stage_time_RSS")
    profile=pd.read_csv(p2/"profile_runs.csv").groupby(["dataset","n","kind","session"])[["wall_s","peak_rss_mib"]].median().reset_index()
    save(profile,"Figure3_plot_data")
    sens=pd.read_csv(p2/"sensitivity.csv")
    ss=sens.groupby(["dataset","sample_seed","arm","value"]).macro_f1.mean()
    avg=ss.xs(42,level="sample_seed").groupby(["arm","value"]).mean()*100
    save(avg.rename("macro_f1_percent").reset_index(),"Figure2ab_plot_data")
    noise=pd.read_csv(p1/"noise.csv").groupby(["dataset","classifier","arm","noise"]).macro_f1.mean().groupby(["classifier","arm","noise"]).mean()*100
    save(noise.rename("macro_f1_percent").reset_index(),"Figure2c_plot_data")
    fig,ax=plt.subplots(1,3,figsize=(10,3.2))
    for axis,arm,label in zip(ax[:2],["beta","lambda"],[r"$\beta$",r"$\lambda$"]):
        v=avg.xs(arm,level="arm")
        axis.plot(v.index,v.values,marker="o");axis.set_xlabel(label);axis.set_ylabel("Macro-F1 (%)")
    ax[0].set_title("(a) Threshold");ax[1].set_title("(b) Scaling")
    for (clf,arm),g in noise.groupby(level=["classifier","arm"]):
        v=g.droplevel(["classifier","arm"])
        ax[2].plot(v.index,v.values,marker="o",label=f"{clf} / {'H' if arm=='H_local' else 'X'}")
    ax[2].set_xlabel("Noise SD");ax[2].set_ylabel("Macro-F1 (%)");ax[2].set_title("(c) Noise");ax[2].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/"Figure2.pdf");plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(8,3.1))
    for (ds,kind,session),g in profile.groupby(["dataset","kind","session"]):
        g=g.sort_values("n"); lab=f"{ds} / {'H' if kind=='local' else 'D'}"
        ax[0].plot(g.n,g.wall_s,marker="o",label=lab);ax[1].plot(g.n,g.peak_rss_mib,marker="o",label=lab)
    ax[0].set_yscale("log")
    for a,y in zip(ax,["Wall time (s)","Sampled peak RSS (MiB)"]):
        a.set_xscale("log");a.set_xlabel("Sample size");a.set_ylabel(y);a.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/"Figure3.pdf");plt.close(fig)
    print("Tables 4–12 and Figure 2–3 numeric data regenerated from unrounded records:",out)


if __name__=="__main__":
    main()
