"""Frozen offline comparison, probability calibration and aggregate audit."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             log_loss, precision_recall_curve, confusion_matrix)
from sklearn.inspection import permutation_importance

SEED=2027
MODELS=("logistic","gradient_boosting")


def probability(model,x):
    return np.clip(model.predict_proba(x)[:,1],1e-8,1-1e-8)


def logit(p):
    p=np.clip(p,1e-8,1-1e-8)
    return np.log(p/(1-p)).reshape(-1,1)


def calibrate(raw,y):
    return LogisticRegression(C=100,max_iter=1000).fit(logit(raw),y)


def calibrated(model,p):
    return probability(model,logit(p))


def metrics(y,p):
    return {"roc_auc":float(roc_auc_score(y,p)),"average_precision":float(average_precision_score(y,p)),
            "brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1])),
            "prevalence":float(np.mean(y))}


def reliability(y,p,bins=10):
    rows=[]
    for i in range(bins):
        mask=(p>=i/bins)&(p<((i+1)/bins) if i<bins-1 else p<=1)
        if mask.any():
            rows.append({"bin":i,"count":int(mask.sum()),"mean_probability":float(p[mask].mean()),"observed_rate":float(y[mask].mean())})
    return rows


def review_metrics(y,p,threshold):
    tn,fp,fn,tp=confusion_matrix(y,p>=threshold,labels=[0,1]).ravel()
    return {"threshold":float(threshold),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
            "precision":float(tp/max(1,tp+fp)),"recall":float(tp/max(1,tp+fn)),
            "review_rate":float((tp+fp)/len(y)),"fpr":float(fp/max(1,fp+tn))}


def choose_threshold(y,p,review_budget):
    # A validation-only threshold, maximizing recall among feasible review rates.
    candidates=np.r_[np.unique(p),1.0]
    order=np.argsort(p)[::-1]
    ranked=p[order]; positives=y[order]
    n=len(p); limit=int(review_budget*n)
    end=np.flatnonzero(np.r_[ranked[:-1]!=ranked[1:],True])+1
    allowed=end[end<=limit]
    if len(allowed)==0:
        return 1.0
    k=int(allowed[-1])
    return float(ranked[k-1])


def credit_split(y):
    idx=np.arange(len(y))
    rest,test=train_test_split(idx,test_size=.20,stratify=y,random_state=SEED)
    rest,validation=train_test_split(rest,test_size=.1875,stratify=y[rest],random_state=SEED+1)
    fit,cal=train_test_split(rest,test_size=.230769230769,stratify=y[rest],random_state=SEED+2)
    return fit,cal,validation,test


def fraud_split(time):
    # Temporal cuts by elapsed time, not randomized rows or outcome labels.
    cuts=np.quantile(time,[.5,.65,.8])
    return tuple(np.flatnonzero(mask) for mask in (time<cuts[0],(time>=cuts[0])&(time<cuts[1]),(time>=cuts[1])&(time<cuts[2]),time>=cuts[2]))


def psi(reference,current):
    edges=np.unique(np.quantile(reference,np.linspace(0,1,11)))
    if len(edges)<2:
        return None
    edges[0]=-np.inf; edges[-1]=np.inf
    a=np.histogram(reference,bins=edges)[0]+.5
    b=np.histogram(current,bins=edges)[0]+.5
    a=a/a.sum(); b=b/b.sum()
    return float(np.sum((b-a)*np.log(b/a)))


def group_audit(y,p,groups,threshold):
    out=[]
    for group in sorted(np.unique(groups)):
        m=groups==group
        if m.sum()<100 or len(np.unique(y[m]))<2:
            continue
        out.append({"group":str(group),"n":int(m.sum()),"prevalence":float(y[m].mean()),
                    "mean_probability":float(p[m].mean()),"brier":float(brier_score_loss(y[m],p[m])),
                    **review_metrics(y[m],p[m],threshold)})
    return out


def evaluate(frame,task):
    y=frame.target.to_numpy(dtype=int)
    if task=="credit":
        # Demographics are held out of model inputs; only aggregate audit uses them.
        groups={"recorded_sex":frame.SEX.to_numpy(),"age_band":pd.cut(frame.AGE,[0,29,44,59,120],labels=["under 30","30–44","45–59","60+"],include_lowest=True).astype(str).to_numpy()}
        x=frame.drop(columns=["target","ID","SEX","AGE","MARRIAGE","EDUCATION"])
        split=credit_split(y)
        budget=.20
    else:
        groups={}
        x=frame.drop(columns=["target","Time"])
        split=fraud_split(frame.Time.to_numpy())
        budget=.01
    fit,cal,val,test=split
    if any(len(np.unique(y[i]))!=2 for i in split):
        raise ValueError("Both classes required in each split")
    models={
        "logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced",random_state=SEED)),
        "gradient_boosting":HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=2,class_weight="balanced",random_state=SEED)
    }
    fitted={}
    validation={}
    for name,m in models.items():
        m.fit(x.iloc[fit],y[fit])
        c=calibrate(probability(m,x.iloc[cal]),y[cal])
        p=calibrated(c,probability(m,x.iloc[val]))
        validation[name]=metrics(y[val],p)
        fitted[name]=(m,c,p)
    selected=max(validation,key=lambda name:validation[name]["average_precision"])
    m,c,pv=fitted[selected]
    threshold=choose_threshold(y[val],pv,budget)
    raw=probability(m,x.iloc[test]); p=calibrated(c,raw); yt=y[test]
    # Global, noncausal validation-set permutation importance, never test-driven selection.
    pi=permutation_importance(m,x.iloc[val],y[val],scoring="average_precision",n_repeats=3,random_state=SEED,n_jobs=1,max_samples=1.0)
    importance=sorted([{"feature":str(col),"mean_ap_drop":float(v),"std":float(s)} for col,v,s in zip(x.columns,pi.importances_mean,pi.importances_std)],key=lambda z:z["mean_ap_drop"],reverse=True)
    threshold_grid=sorted(set([threshold]+[float(v) for v in np.quantile(pv,[.5,.75,.9,.95,.98,.99,.995,.999])]))
    result={"task":task,"selected":selected,"validation":validation,
            "splits":{name:{"rows":len(idx),"positives":int(y[idx].sum())} for name,idx in zip(("fit","calibration","validation","test"),split)},
            "test_raw":metrics(yt,raw),"test_calibrated":metrics(yt,p),
            "test_comparison":{name:metrics(yt,calibrated(model_cal,probability(model,x.iloc[test]))) for name,(model,model_cal,_) in fitted.items()},
            "review_budget_validation":budget,"validation_review":review_metrics(y[val],pv,threshold),
            "test_review":review_metrics(yt,p,threshold),"threshold_grid": [review_metrics(yt,p,t) for t in threshold_grid],
            "reliability":reliability(yt,p),"importance":importance,
            "score_psi_validation_to_test":psi(pv,p),
            "group_audit":{name:group_audit(yt,p,values[test],threshold) for name,values in groups.items()},
            "limitations":"Research only. Review flags are not loan decisions or fraud accusations. No production authorization. Credit split is stratified, not temporal; fraud covers only two historical days. Aggregate fairness and drift diagnostics are not compliance certifications."}
    return result


def run(raw,output):
    output.mkdir(parents=True,exist_ok=True)
    for task in ("credit","fraud"):
        frame=pd.read_csv(raw/f"{task}.csv")
        result=evaluate(frame,task)
        (output/f"{task}_metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print(task.upper()+"_METRICS "+json.dumps(result,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    run(a.raw,a.output)
