"""Algorithm 1 retained-state interface using the frozen numerical kernel.

This adapter is packaging code; original benchmark/audit computations used
frozen_core.build_partition/run_audit. It exposes the same representation to
new queries without refitting the reference bank, as described in R1.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits
import frozen_core as core


@dataclass
class ReferenceState:
    preprocessor: object
    X: np.ndarray
    y: np.ndarray
    cover: object
    memberships: np.ndarray
    labels: np.ndarray
    settings: dict


def fit_ref(frame, labels, categorical, vocabulary):
    p=core.FoldPreprocessor().fit(frame,categorical)
    _,X=p.transform(frame)
    cover=core.CoverGamma().fit(X)
    encoder=LabelEncoder()
    encoder.classes_=np.asarray(vocabulary)
    y=encoder.transform(labels)
    return ReferenceState(p,X,y,cover,cover.transform(X),encoder.classes_.copy(),
                          dict(block=core.BLOCK,anchors=core.ANCHORS,shrink=core.SHRINK))


def query_bank(state, features, specs):
    assert state.settings==dict(block=core.BLOCK,anchors=core.ANCHORS,shrink=core.SHRINK)
    _,B=state.preprocessor.transform(features)
    Q=state.cover.transform(B)
    idx,D=core.nearest(state.X,B,max(cfg["k"] for cfg,_ in specs.values()))
    supports={key:core.local_support(idx,D,Q,state.memberships,state.y,len(state.labels),cfg,kind)[0]
              for key,(cfg,kind) in specs.items()}
    return B,supports


def ref_bank(frame, labels, categorical, vocabulary, queries, specs):
    s=fit_ref(frame,labels,categorical,vocabulary)
    return query_bank(s,queries,specs)


def build_train(data, ref, specs, seed):
    le,_=core.fold_labels(data,ref)
    z=core.crossfit_bank(data,ref,le,specs,seed)
    state=fit_ref(data["X"].iloc[ref],data["y"][ref],data["cat"],le.classes_)
    return state,z


@dataclass
class FittedModel:
    configuration: dict
    reference: ReferenceState
    classifier: object


def fit_selected(data, ref, cfg, classifier, seed):
    specs={"H":(dict(cfg),"local")}
    state,z=build_train(data,ref,specs,seed)
    estimator=core.classifier(classifier,len(state.labels),state.X)
    with threadpool_limits(limits=core.JOBS):
        estimator.fit(core.hybrid(state.X,z["H"],cfg["lam"]),state.y)
    return FittedModel(dict(cfg),state,estimator)


def predict(model, features):
    cfg=model.configuration
    B,z=query_bank(model.reference,features,{"H":(cfg,"local")})
    with threadpool_limits(limits=core.JOBS):
        prediction=model.classifier.predict(core.hybrid(B,z["H"],cfg["lam"]))
    return model.reference.labels[prediction.astype(int)]
