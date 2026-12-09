import numpy as np
from risklab.evaluate import credit_split, fraud_split, choose_threshold, review_metrics, reliability, psi, calibrate, calibrated, group_audit

def test_credit_disjoint_splits():
    y=np.tile([0,0,0,1],250)
    splits=credit_split(y)
    assert sum(map(len,splits))==len(y)
    assert len(set(np.concatenate(splits)))==len(y)

def test_fraud_temporal_splits():
    time=np.repeat(np.arange(100),3)
    splits=fraud_split(time)
    for a,b in zip(splits,splits[1:]):
        assert time[a].max()<time[b].min()
    assert sum(map(len,splits))==len(time)

def test_threshold_budget_and_ties():
    p=np.array([.9,.8,.8,.4,.1])
    y=np.array([1,0,1,0,0])
    t=choose_threshold(y,p,.4)
    assert t==.9
    assert review_metrics(y,p,t)["review_rate"]<=.4

def test_confusion_accounting():
    m=review_metrics(np.array([1,0,1,0]),np.array([.8,.7,.1,.2]),.5)
    assert (m["tp"],m["fp"],m["fn"],m["tn"])==(1,1,1,1)

def test_reliability_counts():
    p=np.array([0.,.1,.5,.9,1.])
    rows=reliability(np.array([0,0,1,0,1]),p)
    assert sum(r["count"] for r in rows)==len(p)

def test_psi_identical():
    a=np.linspace(0,1,100)
    assert abs(psi(a,a))<1e-12
    assert psi(np.ones(100),a) is None

def test_calibration_probabilities():
    p=np.linspace(.01,.99,100)
    y=(p>.5).astype(int)
    q=calibrated(calibrate(p,y),p)
    assert np.all((q>0)&(q<1))
    assert np.all(np.diff(q)>=0)

def test_group_audit_counts():
    y=np.tile([0,1],150)
    p=np.linspace(.01,.99,300)
    groups=np.repeat(["A","B"],150)
    rows=group_audit(y,p,groups,.5)
    assert sum(r["n"] for r in rows)==len(y)
