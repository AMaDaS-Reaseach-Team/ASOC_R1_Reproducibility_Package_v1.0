"""Verify completed audit exports against frozen R1 assignments and scores."""
from pathlib import Path
from collections import Counter
from itertools import product
import argparse
import ast
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def paired(d):
    d = np.asarray(d)
    a = d[abs(d) > 1e-12]
    r = rankdata(abs(a))
    wp, wm = r[a > 0].sum(), r[a < 0].sum()
    total, w = wp + wm, min(wp, wm)
    null = np.array([np.dot(r, b) for b in product([0, 1], repeat=len(a))])
    p = np.mean(np.minimum(null, total-null) <= w+1e-12)
    ci = np.percentile(np.random.default_rng(42).choice(d, (10000, len(d)), replace=True).mean(axis=1)*100, [2.5, 97.5])
    return dict(n=len(d), nonzero=len(a), mean_pp=100*d.mean(), median_pp=100*np.median(d), wins=int((d>1e-12).sum()), ties=int((abs(d)<=1e-12).sum()), losses=int((d< -1e-12).sum()), W=w, p=p, rb=(wp-wm)/total if total else 0, ci_low=ci[0], ci_high=ci[1])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--uploads", type=Path, default=Path("upload"))
    p.add_argument("--frozen", type=Path, default=Path("supplement_prepared"))
    p.add_argument("--out", type=Path, default=Path("verified_audit"))
    args=p.parse_args()
    out=args.out; out.mkdir(exist_ok=True)
    data=args.frozen/"data"
    archived=pd.read_csv(data/"archived_fold_scores.csv").set_index(["dataset","fold","classifier","arm"])
    selections=pd.read_csv(data/"selections.csv").set_index(["dataset","fold","classifier"])
    splits=pd.read_csv(data/"fold_assignments.csv")
    inner=pd.read_csv(data/"inner_assignments.csv")
    counts=pd.read_csv(data/"dataset_audit.csv",dtype={"label":str})
    names=["wine","heart-statlog","breast","vehicle","segment","page-blocks","magic","adult","bank","shuttle","covertype","mnist_784"]
    assert set(names)==set(splits.dataset.unique())
    expected={(x,y) for x in names for y in range(5)}
    assert not splits.duplicated(["dataset","row_id"]).any()
    assert not inner.duplicated(["dataset","outer_fold","row_id"]).any()
    joined=inner.merge(splits,on=["dataset","row_id"],validate="many_to_one")
    assert len(splits)==128666 and len(inner)==len(joined)==514664
    assert not (joined.outer_fold==joined.test_fold).any()
    keys={(c,a) for c in ("SVM","kNN","RF","XGB") for a in ("X","D","H","Hdist")}
    arm_map={"X":"X","D":"H_distance","H":"H_local","Hdist":"H_distance_matched"}
    grid={"a":(15,0.),"b":(50,.5),"c":(15,.5),"d":(50,0.)}
    seen=set(); totals=Counter(); diffs=[]; table={k:[] for k in ["metrics","invariance","call_audit","confusion","cases","neighbors","supports"]}
    pool_labels={}; case_counts=[]; hashes={}; envs=[]; recalls=[]
    for path in sorted(args.uploads.glob("ASOC_R1_new_audit_backup*.zip")):
        print("Checking",path.name,flush=True)
        hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            env=json.loads(z.read("audit_full/environment.json")); envs.append(env)
            assert not env["smoke"] and set(env["models"])=={c for c,a in keys}
            for filename,digest in env["code_sha256"].items():
                assert hashlib.sha256((args.frozen/filename).read_bytes()).hexdigest()==digest
            status=json.loads(z.read("audit_full/status.json"))
            files=[n for n in z.namelist() if "/folds/" in n and n.endswith(".json")]
            assert status["completed_folds"]==len(files) and status["all_invariance_passed"]
            exported=pd.read_csv(z.open("audit_full/oof.csv"),dtype={"true_label":str,"prediction":str})
            local_tables={k:[] for k in table}
            export_groups=exported.groupby(["dataset","fold"])
            for filename in sorted(files):
                doc=json.loads(z.read(filename)); ds,i=doc["dataset"],doc["fold"]; r=doc["result"]
                assert r["passed"] and (ds,i) in expected and (ds,i) not in seen
                seen.add((ds,i)); print(" ",ds,i,flush=True)
                sp=splits[splits.dataset==ds]; test=set(sp.loc[sp.test_fold==i,"row_id"]); train=set(sp.loc[sp.test_fold!=i,"row_id"])
                assert not test&train
                totals["test_rows"]+=len(test)
                for k in table:
                    for record in r[k]: assert (record["dataset"],record["fold"])==(ds,i)
                    table[k].extend(r[k]); local_tables[k].extend(r[k])
                check_keys={(v["classifier"],v["arm"]) for v in r["invariance"]}
                assert len(r["invariance"])==len(keys) and check_keys==keys
                for v in r["invariance"]:
                    assert v["n_test"]==len(test)==v["labels_changed"] and v["n_reference"]==len(train)
                    assert v["selected_equal"] and v["original_features_equal"] and not v["predictions_changed"]
                    totals["serialization_mismatches"]+=int(not v["serialized_model_equal"])
                    assert all(v[k]==0 for k in ["max_abs_Z_test","max_abs_Z_train","max_abs_inner_score_delta"])
                calls=pd.DataFrame(r["call_audit"])
                assert len(calls)==32 and calls[["trial","inner","stage","cf"]].drop_duplicates().shape[0]==32
                assert not calls[["self_matches","id_overlap"]].to_numpy().any()
                for (trial,j),g in calls.groupby(["trial","inner"]):
                    assert trial in ("original","perturbed") and j in (-1,0,1,2)
                    if j==-1: q=test; ref=train
                    else:
                        q=set(inner.loc[(inner.dataset==ds)&(inner.outer_fold==i)&(inner.inner_fold==j),"row_id"])
                        assert q<=train
                        ref=train-q
                    query=g[g.stage=="query"]; cf=g[g.stage=="crossfit"]
                    assert len(query)==1 and query.cf.iloc[0]==-1
                    assert query.n_reference.iloc[0]==len(ref) and query.n_query.iloc[0]==len(q)
                    assert set(cf.cf)=={0,1,2} and len(cf)==3 and cf.n_query.sum()==len(ref)
                    assert ((cf.n_reference+cf.n_query)==len(ref)).all() and cf.n_query.max()-cf.n_query.min()<=1
                oof=pd.DataFrame(r["oof"])
                # Exact duplicate-free row identities and equality with CSV export.
                index=["classifier","arm","row_id"]
                assert not oof.duplicated(index).any() and len(oof)==len(test)*len(keys)
                a=oof.sort_values(index).reset_index(drop=True)
                b=export_groups.get_group((ds,i)).sort_values(index).reset_index(drop=True)[a.columns]
                pd.testing.assert_frame_equal(a,b,check_dtype=False)
                totals["oof_rows"]+=len(oof)
                wide=oof.pivot(index="row_id",columns=["classifier","arm"],values="prediction")
                labels=oof.drop_duplicates("row_id").set_index("row_id").true_label
                assert set(labels.index)==test and set(wide.columns)==keys and not wide.isna().any().any()
                assert oof.groupby("row_id").true_label.nunique().eq(1).all()
                pool_labels.setdefault(ds,{}).update(labels.to_dict())
                vocab=sorted(counts.loc[counts.dataset==ds,"label"].tolist())
                assert set(labels)==set(vocab)
                cms=pd.DataFrame(r["confusion"])
                assert not cms.duplicated(["classifier","arm","true_label","predicted_label"]).any()
                metrics=pd.DataFrame(r["metrics"])
                assert len(metrics)==len(keys) and set(zip(metrics.classifier,metrics.arm))==keys
                for m in r["metrics"]:
                    clf,arm=m["classifier"],m["arm"]
                    mat=pd.crosstab(labels,wide[clf,arm]).reindex(index=vocab,columns=vocab,fill_value=0).to_numpy()
                    cm=cms[(cms.classifier==clf)&(cms.arm==arm)].pivot(index="true_label",columns="predicted_label",values="count").reindex(index=vocab,columns=vocab).to_numpy()
                    np.testing.assert_array_equal(mat,cm)
                    tp=mat.diagonal(); true=mat.sum(1); pred=mat.sum(0)
                    recall=np.divide(tp,true,out=np.zeros(len(tp)),where=true>0)
                    f1=np.divide(2*tp,true+pred,out=np.zeros(len(tp),float),where=(true+pred)>0)
                    vals={"accuracy":tp.sum()/mat.sum(),"balanced_accuracy":recall[true>0].mean(),"macro_f1":f1.mean()}
                    assert all(abs(vals[k]-m[k])<1e-12 for k in vals)
                    for l,t,n,rr in zip(vocab,tp,true,recall):
                        recalls.append(dict(dataset=ds,fold=i,classifier=clf,arm=arm,label=l,tp=t,support=n,recall=rr))
                    oldsel=selections.loc[ds,i,clf]
                    assert m["archive_selection_equal"] and m["chosen"]=={"L":oldsel.local,"D":oldsel.distance}
                    key=(ds,i,clf,arm_map[arm])
                    if key in archived.index:
                        old=archived.loc[key]
                        assert abs(m["archived_macro_f1"]-old.macro_f1)<1e-12
                        old_recall=ast.literal_eval(old.class_recall)
                        assert set(old_recall)==set(vocab)
                        np.testing.assert_allclose(recall,[old_recall[l] for l in vocab],atol=1e-12,rtol=0)
                        diffs.append(dict(dataset=ds,fold=i,classifier=clf,arm=arm,**{k:vals[k]-old[k] for k in vals}))
                    else: assert m["archived_macro_f1"] is None
                # Verify outcome categories, reference IDs, weights, and support reconstruction.
                h=wide["SVM","H"]; dd=wide["SVM","Hdist"]
                h_ok=h==labels; d_ok=dd==labels
                categories={"fuzzy_helps":h_ok&~d_ok,"fuzzy_hurts":~h_ok&d_ok,"both_correct":h_ok&d_ok,"both_wrong":~h_ok&~d_ok}
                assert len(r["cases"])==4 and {x["category"] for x in r["cases"]}==set(categories)
                ref_counts=counts[counts.dataset==ds].set_index("label").after-labels.value_counts().reindex(vocab,fill_value=0)
                for c in r["cases"]:
                    cat=c["category"]; cond=categories[cat]; eligible=c["eligible"]
                    case_counts.append(dict(dataset=ds,fold=i,category=cat,all_queries=int(cond.sum()),mixed_eligible=eligible))
                    assert 0<=eligible<=cond.sum()
                    nbr=[x for x in r["neighbors"] if x["category"]==cat]
                    sup=[x for x in r["supports"] if x["category"]==cat]
                    if not eligible:
                        assert c["query_id"] is None and not nbr and not sup
                        continue
                    qid=c["query_id"]; assert cond.loc[qid]
                    assert c["true_label"]==labels.loc[qid] and all(c[a]==wide.loc[qid,("SVM",a)] for a in ("X","D","H","Hdist"))
                    assert c["config"]==selections.loc[ds,i,"SVM"].local
                    k,rho=grid[c["config"][-1]]
                    assert len(nbr)==min(k,len(train)) and len(sup)==len(vocab)
                    assert len({x["reference_id"] for x in nbr})==len(nbr) and all(x["reference_id"] in train and x["query_id"]==qid for x in nbr)
                    assert len({x["label"] for x in nbr})>=2
                    n=pd.DataFrame(nbr).sort_values("rank"); s=pd.DataFrame(sup).set_index("label").reindex(vocab)
                    assert list(n["rank"])==list(range(1,len(n)+1)) and n.distance2.is_monotonic_increasing
                    assert n.distance2.ge(0).all() and n.N_beta.between(0,1).all()
                    wd=np.exp(-n.distance2.to_numpy()/(2*max(n.distance2.iloc[-1],1e-12))); raw=wd*n.N_beta.to_numpy()
                    fallback=raw.sum()<=1e-30; wf=wd if fallback else raw
                    assert fallback==c["fallback"]
                    for name,arr in [("wD",wd),("wF_raw",raw),("wF",wf)]:
                        np.testing.assert_allclose(n[name],arr,atol=1e-12,rtol=1e-12)
                    assert (s.reference_count==ref_counts.reindex(vocab)).all()
                    for a,arr in [("D",wd),("F",wf)]:
                        u=np.array([arr[n.label.to_numpy()==l].sum()/max(ref_counts[l],1)**rho for l in vocab])
                        zz=.95*u/u.sum()+.05/len(vocab) if u.sum()>1e-30 else np.ones(len(vocab))/len(vocab)
                        np.testing.assert_allclose(s["u_"+a],u,atol=1e-12)
                        np.testing.assert_allclose(s["Z_"+a],zz,atol=8e-8,rtol=0)
                    totals["verified_cases"]+=1
            assert len(exported)==sum(len(splits[(splits.dataset==ds)&(splits.test_fold==i)])*16 for ds,i in export_groups.groups)
            # Preserve fold JSON as authority, and cross-check every exported table.
            for name,records in local_tables.items():
                aa=pd.DataFrame(records)
                bb=pd.read_csv(z.open("audit_full/"+name+".csv"),dtype=str,keep_default_na=False)
                assert len(aa)==len(bb)
                if name=="metrics":
                    aa["chosen"]=aa.chosen.map(str)
                for col in aa.columns:
                    if pd.api.types.is_numeric_dtype(aa[col]) and not pd.api.types.is_bool_dtype(aa[col]):
                        np.testing.assert_allclose(pd.to_numeric(aa[col]),pd.to_numeric(bb[col],errors="coerce"),rtol=1e-12,atol=1e-12,equal_nan=True)
                    else:
                        assert aa[col].map(lambda v:"" if pd.isna(v) else str(v)).tolist()==bb[col].tolist(),(path.name,name,col)
            pooled=pd.DataFrame(local_tables["confusion"]).groupby(["dataset","classifier","arm","true_label","predicted_label"],as_index=False)["count"].sum()
            stored=pd.read_csv(z.open("audit_full/confusion_pooled.csv"),dtype={"true_label":str,"predicted_label":str})
            pd.testing.assert_frame_equal(pooled,stored,check_dtype=False)
    assert seen==expected and len(seen)==60
    assert all(e==envs[0] for e in envs)
    # All retained class counts and neighbor labels are checked against full independent OOF IDs.
    for ds,lab in pool_labels.items():
        assert Counter(lab.values())==dict(zip(counts.loc[counts.dataset==ds,"label"],counts.loc[counts.dataset==ds,"after"]))
    for n in table["neighbors"]:
        assert pool_labels[n["dataset"]][n["reference_id"]]==n["label"]
    for k,v in table.items(): pd.DataFrame(v).to_csv(out/(k+".csv"),index=False)
    delta=pd.DataFrame(diffs); delta.to_csv(out/"archive_differences.csv",index=False)
    metrics=pd.DataFrame(table["metrics"])
    m=metrics.groupby(["dataset","classifier","arm"])[["macro_f1","accuracy","balanced_accuracy"]].agg(["mean","std"])
    m.columns=["_".join(x) for x in m.columns];m.to_csv(out/"dataset_mean_sd.csv")
    rec=pd.DataFrame(recalls)
    rec.to_csv(out/"class_recall_fold.csv",index=False)
    recall=rec.groupby(["dataset","classifier","arm","label"]).agg(tp=("tp","sum"),support=("support","sum"),mean_fold_recall=("recall","mean"),sd_fold_recall=("recall","std")).reset_index()
    recall["pooled_recall"]=recall.tp/recall.support
    recall.to_csv(out/"class_recall_pooled.csv",index=False)
    pd.DataFrame(table["confusion"]).groupby(["dataset","classifier","arm","true_label","predicted_label"],as_index=False)["count"].sum().to_csv(out/"confusion_pooled.csv",index=False)
    cc=pd.DataFrame(case_counts);cc.to_csv(out/"case_counts.csv",index=False)
    case=pd.DataFrame(table["cases"]).dropna(subset=["query_id"]).sort_values("query_id").groupby(["dataset","category"],as_index=False).first();case.to_csv(out/"case_selection.csv",index=False)
    wide=metrics.groupby(["dataset","classifier","arm"]).macro_f1.mean().unstack()
    wide["H_minus_Hdist_pp"]=100*(wide.H-wide.Hdist);wide["H_minus_X_pp"]=100*(wide.H-wide.X);wide["H_minus_D_pp"]=100*(wide.H-wide.D)
    wide.to_csv(out/"matched_dataset_means.csv")
    summary=[]
    influence=[]
    for clf in ("SVM","kNN","RF","XGB"):
        sub=wide.xs(clf,level="classifier").reindex(names)
        summary.append(dict(classifier=clf,**{arm+"_mean_pct":100*sub[arm].mean() for arm in keys_arms()},**paired(sub.H-sub.Hdist)))
        for ds in sub.index:
            influence.append(dict(classifier=clf,omitted=ds,**paired((sub.H-sub.Hdist).drop(ds))))
        omitted=["shuttle","page-blocks","covertype"]
        influence.append(dict(classifier=clf,omitted="Shuttle+Page-blocks+Covertype",**paired((sub.H-sub.Hdist).drop(omitted))))
    stat=pd.DataFrame(summary)
    order=np.argsort(stat.p.to_numpy());adj=np.empty(len(stat));adj[order]=np.minimum(1,np.maximum.accumulate(stat.p.to_numpy()[order]*(len(stat)-np.arange(len(stat)))))
    stat["p_holm"]=adj
    stat.to_csv(out/"matched_summary.csv",index=False)
    pd.DataFrame(influence).to_csv(out/"leave_one_out.csv",index=False)
    report=dict(folds=len(seen),datasets=len(pool_labels),inner_assignments=len(inner),inner_in_outer_test=0,bootstrap_dataset_order=names,**totals,metrics=len(metrics),invariance=len(table["invariance"]),calls=len(table["call_audit"]),archive_comparable=len(delta),max_archive_abs=delta[["accuracy","macro_f1","balanced_accuracy"]].abs().max().to_dict(),archive_differences_gt_1e_12=(delta[["accuracy","macro_f1","balanced_accuracy"]].abs()>1e-12).sum().to_dict(),input_sha256=hashes,environment=envs[0])
    (out/"verification.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2));print(stat.to_string(index=False))
def keys_arms():
    return ("X","D","H","Hdist")
if __name__=="__main__":main()
