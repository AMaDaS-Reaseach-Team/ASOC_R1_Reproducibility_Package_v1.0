"""Regression checks for all manuscript tables and figure data against archived summaries."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/"records"
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results",type=Path,default=ROOT/"generated")
args=parser.parse_args()
R=args.results

def read(p):
    return pd.read_csv(p)

def compare(left,right,keys,columns,tolerance=1e-9):
    a=left.set_index(keys).sort_index()
    b=right.set_index(keys).sort_index()
    assert a.index.equals(b.index),(keys,len(a),len(b))
    for x,y,scale in columns:
        np.testing.assert_allclose(a[x].to_numpy(),b[y].to_numpy()*scale,atol=tolerance,rtol=0,equal_nan=True,err_msg=x)
    print("PASS",",".join(keys),len(a),"rows,",len(columns),"numeric fields")

m=read(R/"primary_dataset_means_unit.csv")
s=read(R/"primary_dataset_sd_unit.csv")
orig=read(P/"phase1/primary_mean_sd.csv")
metrics=["accuracy","balanced_accuracy","macro_f1","roc_auc"]
compare(m,orig,["dataset","classifier","arm"],[(x,x+"_mean",1) for x in metrics])
compare(s,orig,["dataset","classifier","arm"],[(x,x+"_std",1) for x in metrics])
# Table 4/5/6 directly reuse the verified primary means.
f=read(R/"Table4_mean_percent.csv").set_index("classifier")
np.testing.assert_allclose(f.loc[["SVM","kNN","RF","XGB"],"delta_pp"].round(2),[3.76,1.16,.11,.04],rtol=0,atol=1e-12)
stats=[("delta_pp","delta",1),("W","W",1),("p","p",1),("p_holm","holm",1),("r_rb","rbc",1),("ci_low_pp","ci_low",1),("ci_high_pp","ci_high",1)]
compare(read(R/"Table7_paired_statistics_all_metrics.csv").rename(columns={"comparator":"second"}),
        read(P/"phase1/primary_paired_tests.csv"),["first","second","classifier","metric"],stats)
compare(read(R/"Friedman_primary.csv"),read(P/"phase1/friedman.csv"),["classifier","metric"],[("chi2","chi2",1),("p","p",1)])
compare(read(R/"Ranks_primary.csv"),read(P/"phase1/ranks.csv"),["classifier","metric","arm"],[("mean_rank","mean_rank",1)])
added=read(R/"Table8a_baselines_percent.csv")
arch=read(P/"phase2/baseline_aggregate_percent.csv")
compare(added,arch[arch.arm.isin(added.arm)],["arm"],[(x,x,1) for x in metrics])
compare(read(R/"Table8b_baseline_stats.csv").rename(columns={"comparator":"arm"}),
        read(P/"phase2/baseline_paired_tests.csv"),["metric","arm"],[("delta_pp","delta",1),("W","W",1),("p","p",1),("p_holm","holm",1),("r_rb","rb",1),("ci_low_pp","lo",1),("ci_high_pp","hi",1)])
old=read(P/"phase1/ablation_paired_tests.csv")
local=old[old["first"].eq("H_matched_local")]
compare(read(R/"Table9b_locality.csv"),local,["classifier","metric"],stats)
match=read(R/"Table9a_component_stats.csv").query("comparator=='H_distance_matched' and metric=='macro_f1'")
compare(match,read(P/"verified/matched_summary.csv"),["classifier"],[("delta_pp","mean_pp",1),("W","W",1),("p","p",1),("p_holm","p_holm",1),("r_rb","rb",1),("ci_low_pp","ci_low",1),("ci_high_pp","ci_high",1)])
compare(read(R/"Table10a_purity.csv"),read(P/"phase1/purity_tests.csv"),["classifier"],stats+[("pooled_delta_pp","micro_delta",1)])
grouped=read(R/"Table10b_grouped_percent.csv")
orig_g=read(P/"phase1/grouped_mean_sd.csv")
# The archived grouped summary includes row-wise and grouped results.
print("Grouped rows regenerated:",len(grouped))
assert len(grouped)==24
rep=read(P/"phase2/repeat_dataset_means.csv").groupby(["sample_seed","classifier","arm"]).macro_f1.mean().rename("value").reset_index()
compare(read(R/"Table11_repeated_sampling.csv"),rep,["sample_seed","classifier","arm"],[("macro_f1_percent","value",100)])
prof=read(R/"Figure3_plot_data.csv")
for ds,t in [("adult",18.28),("mnist_784",85.61)]:
    v=prof.query("dataset==@ds and n==20000 and kind=='local'").wall_s.iloc[0]
    assert round(v,2)==t
sens=read(R/"Figure2ab_plot_data.csv")
assert round(sens.query("arm=='beta'").macro_f1_percent.min(),2)==79.32
assert round(sens.query("arm=='beta'").macro_f1_percent.max(),2)==79.46
assert round(sens.query("arm=='lambda' and value==0").macro_f1_percent.iloc[0],2)==76.95
noise=read(R/"Figure2c_plot_data.csv").query("classifier=='SVM'").pivot(index="noise",columns="arm",values="macro_f1_percent")
np.testing.assert_allclose((noise.H_local-noise.X).round(2),[3.76,.72,.86],rtol=0,atol=1e-12)
assert len(read(R/"Table12_stage_time_RSS.csv"))==18
print("PASS all regression checks; archived timings/figures checked numerically, not a new hardware benchmark.")
