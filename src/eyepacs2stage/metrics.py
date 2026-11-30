from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss


def threshold_by_f1(y_true, y_prob, grid=None):
    y=np.asarray(y_true,dtype=int); p=np.asarray(y_prob,dtype=float)
    if grid is None: grid=np.linspace(0.01,0.99,99)
    values=[]
    for t in grid:
        pred=(p>=t).astype(int)
        values.append((f1_score(y,pred,zero_division=0), float(t)))
    best_f1=max(x[0] for x in values)
    # deterministic tie-break: closest to 0.5, then lower threshold
    candidates=[x for x in values if np.isclose(x[0],best_f1,rtol=0,atol=1e-12)]
    return min(candidates,key=lambda x:(abs(x[1]-0.5),x[1]))[1]


def ece_binary(y_true,y_prob,n_bins=15):
    y=np.asarray(y_true,dtype=int); p=np.asarray(y_prob,dtype=float)
    edges=np.linspace(0,1,n_bins+1); total=len(y); ece=0.0
    for i in range(n_bins):
        lo,hi=edges[i],edges[i+1]
        mask=(p>=lo)&(p<hi if i<n_bins-1 else p<=hi)
        if mask.any(): ece += mask.mean()*abs(y[mask].mean()-p[mask].mean())
    return float(ece)


def binary_metrics(y_true,y_prob,threshold):
    y=np.asarray(y_true,dtype=int); p=np.asarray(y_prob,dtype=float); pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    specificity=tn/(tn+fp) if tn+fp else float('nan')
    out={
        'threshold':float(threshold),'accuracy':float(accuracy_score(y,pred)),
        'precision':float(precision_score(y,pred,zero_division=0)),
        'recall':float(recall_score(y,pred,zero_division=0)),
        'specificity':float(specificity),'f1':float(f1_score(y,pred,zero_division=0)),
        'auroc':float(roc_auc_score(y,p)),'pr_auc':float(average_precision_score(y,p)),
        'brier':float(brier_score_loss(y,p)),'ece15':ece_binary(y,p,15),
        'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
    }
    return out,pred
