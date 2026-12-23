# Core copied, without algorithmic changes, from FBCRM_LCB_Nested_Original11_Selected12_NoMNIST (1).ipynb cells 5-10 and 12.
import numpy as np
import pandas as pd
import inspect, time
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
from threadpoolctl import threadpool_limits
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score
SEED=42; JOBS=2; ANCHORS=32; BLOCK=128; SHRINK=.05; CF_FOLDS=3; OUTER_MODE='iid'; SMOKE=False
GRID=[dict(id='a',k=15,beta=.5,rho=0.,lam=.5),dict(id='b',k=50,beta=.5,rho=.5,lam=1.),dict(id='c',k=15,beta=.8,rho=.5,lam=1.),dict(id='d',k=50,beta=.3,rho=0.,lam=.5)]

# CELL05 | Fold-wise preprocessing
class FoldPreprocessor:
    # Numeric median and categorical one-hot fitted on train only. Missing category is explicit.
    # Constant/empty numeric columns and constant one-hot columns removed on train only.
    def fit(self,X,cat):
        self.cat=list(cat); self.num=[c for c in X if c not in self.cat]
        a=self.numeric(X); self.nkeep=np.any(np.isfinite(a),axis=0)
        a=a[:,self.nkeep]; self.imp=SimpleImputer(strategy='median') if a.shape[1] else None
        a=self.imp.fit_transform(a) if self.imp else a
        self.nvar=np.ptp(a,axis=0)>1e-12 if a.shape[1] else np.zeros(0,bool)
        a=a[:,self.nvar]; self.n_num=a.shape[1]; self.scaler=MinMaxScaler(clip=True).fit(a) if self.n_num else None
        self.enc=OneHotEncoder(handle_unknown='ignore',dtype=np.float32,**({'sparse_output':False} if 'sparse_output' in inspect.signature(OneHotEncoder).parameters else {'sparse':False})) if self.cat else None
        b=self.enc.fit_transform(self.categorical(X)) if self.enc else np.empty((len(X),0))
        self.cvar=np.ptp(b,axis=0)>0 if b.shape[1] else np.zeros(0,bool)
        if self.n_num+int(self.cvar.sum())==0: raise ValueError('All training features constant/empty')
        return self
    def numeric(self,X):
        a=X[self.num].to_numpy(dtype=np.float64,na_value=np.nan,copy=True); a[~np.isfinite(a)]=np.nan; return a
    def categorical(self,X):
        # Prefix observed strings to distinguish literal missing-marker strings.
        return np.column_stack([X[c].map(lambda v:'M:' if pd.isna(v) else 'V:'+str(v)).to_numpy() for c in self.cat]) if self.cat else np.empty((len(X),0),object)
    def transform(self,X):
        a=self.numeric(X)[:,self.nkeep]; a=self.imp.transform(a) if self.imp else a; a=a[:,self.nvar]
        b=self.enc.transform(self.categorical(X))[:,self.cvar] if self.enc else np.empty((len(X),0))
        scaled=self.scaler.transform(a) if self.scaler else a
        return np.ascontiguousarray(np.hstack([a,b]),dtype=np.float32),np.ascontiguousarray(np.hstack([scaled,b]),dtype=np.float32)


def partition(d,ref,q):
    p=FoldPreprocessor().fit(d['X'].iloc[ref],d['cat']); _,A=p.transform(d['X'].iloc[ref]); _,B=p.transform(d['X'].iloc[q]); return p,A,B
# Only ref rows determine preprocessing; label coding is handled independently.


# CELL06 | Gamma fit/transform: corrected fuzzy covering and legacy comparator
# Revised construction (a substantive change from original Eq.9):
# c_v(x)=exp(-||x-p_v||²/(2*s²)); Gamma_v(x)=c_v(x)/max_w c_w(x).
# Stable exponent subtraction makes max Gamma exactly 1 for every object, including test.
# Therefore {Gamma_v} is a fuzzy beta-covering for every beta in (0,1].
# p_v and s learned from training FEATURES only. Prototype co-membership is not a metric.
class CoverGamma:
    def fit(self,A):
        k=min(ANCHORS,len(A)); km=MiniBatchKMeans(n_clusters=k,random_state=SEED,n_init=3,batch_size=min(1024,max(k,len(A))),max_iter=100)
        with threadpool_limits(limits=JOBS): km.fit(A)
        self.anchors=km.cluster_centers_.astype(np.float64)
        # Median nearest positive inter-anchor distance (robust training-only bandwidth).
        D=euclidean_distances(self.anchors,squared=False); np.fill_diagonal(D,np.inf); D[D<=1e-12]=np.inf
        nearest=D.min(axis=1); finite=nearest[np.isfinite(nearest)]
        self.s=max(float(np.median(finite)) if len(finite) else 1.,1e-6)
        return self
    def affinity(self,A):
        D=euclidean_distances(A.astype(np.float64),self.anchors,squared=True)
        return np.exp(-D/(2*self.s**2))
    def transform(self,A):
        D=euclidean_distances(A.astype(np.float64),self.anchors,squared=True)
        D-=D.min(axis=1,keepdims=True)
        return np.exp(-D/(2*self.s**2)).astype(np.float32)


# CELL07 | Local reference selection; exact Euclidean search in bounded blocks
# Deterministic reference-row tie resolution; squared distances rounded at 12 decimals.
def nearest(A,B,k):
    k=min(k,len(A)); ai=np.asarray(A,dtype=np.float64); bi=np.asarray(B,dtype=np.float64)
    idx=np.empty((len(B),k),np.int64); dist=np.empty((len(B),k),np.float64)
    with threadpool_limits(limits=JOBS):
        for start in range(0,len(B),BLOCK):
            end=min(start+BLOCK,len(B)); D=euclidean_distances(bi[start:end],ai,squared=True); D=np.round(np.maximum(D,0.),12)
            # Partial selection with exact, deterministic handling of boundary ties.
            kth=np.partition(D,k-1,axis=1)[:,k-1]
            for j,row in enumerate(D):
                lo=np.flatnonzero(row<kth[j]); eq=np.flatnonzero(row==kth[j]); sel=np.r_[lo,eq[:k-len(lo)]]
                sel=sel[np.lexsort((sel,row[sel]))]; idx[start+j]=sel; dist[start+j]=row[sel]
    return idx,dist
# Locality gates aggregation, NOT the underlying fuzzy rough approximation operator.
def cover_local(Q,G,idx,beta):
    assert 0<beta<=1
    out=np.zeros(idx.shape,np.float32)
    for v in range(Q.shape[1]):
        eligible=Q[:,v]>=beta
        if eligible.any(): out[eligible]=np.maximum(out[eligible],np.minimum(Q[eligible,v,None],G[idx[eligible],v]))
    return out


# CELL08 | LCB-FBCRM mathematical construction
# W(q,r) = 1[r in L_k(q)] * exp(-d²/(2*s_q²)) * N_beta(q,r).
# N_beta = max_{v:Gamma(q,v)>=beta} min(Gamma(q,v),Gamma(r,v)).
# s_q² = max(kth squared distance,1e-12).  rho corrects reference class prevalence.
# Distance-only uses precisely the same local support, normalization, rho, and fusion.
# Reference-class counts and all parameters depend on training reference rows only.
# Optional fixed global cover control uses rho=0, no local kernel, no shrink (same as old aggregation).
def normalized_support(weights,labels,counts,rho,shrink=SHRINK):
    weights=np.asarray(weights,dtype=np.float64); labels=np.asarray(labels,dtype=int); counts=np.asarray(counts,dtype=float)
    k=len(counts); n=len(weights); z=np.zeros((n,k),float)
    for c in range(k): z[:,c]=np.sum(weights*(labels==c),axis=1)/(max(counts[c],1.)**rho)
    sums=z.sum(axis=1); ok=sums>1e-30
    z[ok]/=sums[ok,None]; z[~ok]=1/k
    return ((1-shrink)*z+shrink/k).astype(np.float32)
def local_support(idx,D,Q,G,y,kclasses,cfg,kind='local'):
    k=min(cfg['k'],idx.shape[1]); ids=idx[:,:k]; d=D[:,:k]; sig=np.maximum(d[:,-1:],1e-12)
    kernel=np.exp(-d/(2*sig)); w=kernel.copy(); zero=np.zeros(len(w),bool)
    if kind in ('local','no_beta'):
        if kind=='local': cover=cover_local(Q,G,ids,cfg['beta'])
        else: # same max-min aggregation, but all covering elements eligible
            cover=np.zeros(ids.shape,np.float32)
            for v in range(Q.shape[1]): cover=np.maximum(cover,np.minimum(Q[:,v,None],G[ids,v]))
        w*=cover; zero=w.sum(axis=1)<=1e-30; w[zero]=kernel[zero] # explicit distance-only fallback
    elif kind!='distance': raise ValueError(kind)
    counts=np.bincount(y,minlength=kclasses)
    z=normalized_support(w,y[ids],counts,cfg['rho'])
    effective=w.sum(axis=1)**2/np.maximum((w*w).sum(axis=1),1e-60)
    return z,dict(fallback=int(zero.sum()),effective_n=float(effective.mean()),n_query=len(z))
def global_support(Q,G,y,kclasses,beta=.5):
    out=np.empty((len(Q),kclasses),np.float32); counts=np.bincount(y,minlength=kclasses); Y=np.eye(kclasses)[y]
    with threadpool_limits(limits=JOBS):
        for i in range(0,len(Q),BLOCK):
            q=Q[i:i+BLOCK]; W=np.zeros((len(q),len(G)),np.float32)
            for v in range(q.shape[1]):
                j=np.flatnonzero(q[:,v]>=beta)
                if len(j): W[j]=np.maximum(W[j],np.minimum(q[j,v,None],G[None,:,v]))
            z=W.astype(np.float64)@Y; s=z.sum(1); ok=s>1e-30; z[ok]/=s[ok,None]; z[~ok]=counts/counts.sum(); out[i:i+len(q)]=z
    return out
# Properties: coverage and reflexivity of N_beta, pointwise antitone in beta;
# Z in simplex; local W need not be symmetric/transitive. No universal accuracy/margin claim.
# Fallback activates when local covering weight vanishes; report its rate.
# Fixed counts, support, rho: u_c=sum(w_r*1[y_r=c])/max(n_c,1)^rho.
# For s=||u||_1>0 and t=||v||_1>0, ||u/s-v/t||_1 <= 2||u-v||_1/min(s,t).
# Uniform shrink multiplies the bound by (1-SHRINK). No unconditional global Lipschitz claim:
# top-k changes, beta eligibility transitions, and the numerical fallback can be discontinuous.
# Antitonicity is asserted only for the underlying N_beta (and pre-fallback W at fixed k),
# not normalized Z or operational fallback weights. Local W need not be reflexive under ties.


# CELL09 | Feature banks for multiple candidates; reference-only fit
# Configured keys are computed on shared preprocessing and reference search.
def bank_specs(full=False):
    out={}
    for c in GRID:
        out['L_'+c['id']]=(c,'local'); out['D_'+c['id']]=(c,'distance')
        if full:
            out['NB_'+c['id']]=(c,'no_beta'); out['NC_'+c['id']]=(dict(c,rho=0.),'local')
    return out
def query_bank(A,B,y,kclasses,specs,global_control=False):
    model=CoverGamma().fit(A); G=model.transform(A); Q=model.transform(B)
    idx,D=nearest(A,B,max(c['k'] for c,_ in specs.values()))
    out={}; diag={}
    for key,(c,kind) in specs.items(): out[key],diag[key]=local_support(idx,D,Q,G,y,kclasses,c,kind)
    if global_control: out['G_fixed']=global_support(Q,G,y,kclasses)
    return out,diag
# No query labels are accepted by query_bank.
def fold_labels(d,ref):
    le=LabelEncoder().fit(d['y'][ref]); return le,le.transform(d['y'][ref])
def label_independent_cf(d,ref,seed):
    n=min(CF_FOLDS,len(ref))
    if OUTER_MODE=='grouped':
        groups=d['groups'][ref]; n=min(n,len(np.unique(groups))); fs=list(GroupKFold(n_splits=n).split(np.zeros(len(ref)),groups=groups))
    else: fs=list(KFold(n_splits=n,shuffle=True,random_state=seed).split(ref))
    return fs


# CELL10 | Fully cross-fitted training representations and inductive inference
# Each CF reference partition fits its OWN preprocessing, anchors, and class support.
# Class vocabulary from the training partition only. CF assignment does not depend on labels.
def crossfit_bank(d,ref,le,specs,seed,global_control=False):
    y=le.transform(d['y'][ref]); k=len(le.classes_); keys=list(specs)+(['G_fixed'] if global_control else [])
    out={key:np.empty((len(ref),k),np.float32) for key in keys}; seen=np.zeros(len(ref),int)
    for r,q in label_independent_cf(d,ref,seed):
        assert not np.intersect1d(r,q).size
        if OUTER_MODE=='grouped': assert not np.intersect1d(d['groups'][ref[r]],d['groups'][ref[q]]).size
        _,A,B=partition(d,ref[r],ref[q]); sub,_=query_bank(A,B,y[r],k,specs,global_control)
        for key in keys: out[key][q]=sub[key]
        seen[q]+=1; del A,B,sub
    assert np.all(seen==1)
    return out
def build_partition(d,ref,q,specs,seed,global_control=False):
    le,y=fold_labels(d,ref); p,A,B=partition(d,ref,q)
    ztr=crossfit_bank(d,ref,le,specs,seed,global_control); zq,diag=query_bank(A,B,y,len(le.classes_),specs,global_control)
    return dict(A=A,B=B,y=y,le=le,p=p,ztr=ztr,zq=zq,diag=diag)
def hybrid(A,Z,lam): return np.ascontiguousarray(np.hstack([A,lam*Z]),dtype=np.float32)
def fixed_gamma(A):
    var=float(A.var(dtype=np.float64)); return 1/(A.shape[1]*var) if var>0 else 1.
# SVM gamma fixed to X-training scale within each comparison, even if representation changes.
# This isolates added coordinates from automatic gamma rescaling.


# CELL12 | Common classifiers, metrics and atomic per-task checkpoints
METRICS=['accuracy','balanced_accuracy','macro_f1','roc_auc']
def classifier(name,k,A):
    if name=='SVM': return SVC(kernel='rbf',C=1.,gamma=fixed_gamma(A),cache_size=256)
    if name=='kNN': return KNeighborsClassifier(n_neighbors=min(5,len(A)),n_jobs=JOBS)
    trees=5 if SMOKE else 100
    if name=='RF': return RandomForestClassifier(n_estimators=trees,random_state=SEED,n_jobs=JOBS)
    if name=='XGB' and XGBClassifier is None: raise ImportError('Install xgboost before running XGB')
    if name=='XGB': return XGBClassifier(n_estimators=trees,max_depth=6,learning_rate=.3,tree_method='hist',random_state=SEED,n_jobs=JOBS,eval_metric='logloss' if k==2 else 'mlogloss',objective='binary:logistic' if k==2 else 'multi:softprob',**({} if k==2 else {'num_class':k}))
    raise ValueError(name)
def fit_score(clf,A,X,T,y,t,labels):
    m=classifier(clf,len(labels),A); t0=time.perf_counter()
    with threadpool_limits(limits=JOBS):
        m.fit(X,y); fit_s=time.perf_counter()-t0; t0=time.perf_counter(); p=m.predict(T)
        auc=None
        if len(labels)==2:
            scores=m.decision_function(T) if hasattr(m,'decision_function') else m.predict_proba(T)[:,1]
            auc=float(roc_auc_score(t,scores))
    rec=recall_score(t,p,labels=np.arange(len(labels)),average=None,zero_division=0)
    return dict(accuracy=float(accuracy_score(t,p)),balanced_accuracy=float(balanced_accuracy_score(t,p)),macro_f1=float(f1_score(t,p,labels=np.arange(len(labels)),average='macro',zero_division=0)),roc_auc=auc,class_recall=dict(zip(map(str,labels),map(float,rec))),fit_s=fit_s,predict_s=time.perf_counter()-t0,n_train=len(y),n_test=len(t),dimension=X.shape[1])
