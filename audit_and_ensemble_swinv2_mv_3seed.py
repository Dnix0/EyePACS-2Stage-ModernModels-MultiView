from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, brier_score_loss, log_loss

ROOT = Path('ensemble_inputs_swinv2_mv_3seed')
OUT = Path('analysis_swinv2_mv_3seed_validation')
OUT.mkdir(exist_ok=True)
SEEDS = [42,1234,2025]
META = ['image','patient_id','eye','dr_grade','stage1_target_geq1','stage2_eligible','stage2_target_geq2','direct_target_geq2']

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def load(stage, seed):
    p=ROOT/f'swinv2_mv_seed{seed}_stage{stage}_val_predictions.csv'
    if not p.exists(): raise FileNotFoundError(p)
    d=pd.read_csv(p)
    req=set(META+['y_true','probability','prediction'])
    miss=req-set(d.columns)
    if miss: raise ValueError(f'{p}: missing {sorted(miss)}')
    if d['image'].duplicated().any(): raise ValueError(f'{p}: duplicate images')
    return p,d.sort_values('image').reset_index(drop=True)

def exact_f1_threshold(y,p):
    # exact unique thresholds, tie: higher recall then lower threshold
    order=np.argsort(-p, kind='mergesort'); ys=y[order]; ps=p[order]
    tp=np.cumsum(ys==1); fp=np.cumsum(ys==0); total_pos=int((y==1).sum())
    cut=np.r_[np.where(ps[:-1] != ps[1:])[0], len(ps)-1]
    TP=tp[cut]; FP=fp[cut]; FN=total_pos-TP
    f1=np.divide(2*TP,2*TP+FP+FN,out=np.zeros_like(TP,dtype=float),where=(2*TP+FP+FN)>0)
    rec=np.divide(TP,total_pos,out=np.zeros_like(TP,dtype=float),where=total_pos>0)
    th=ps[cut]
    best=np.lexsort((th,-rec,-f1))[0]
    return float(th[best])

def metrics(y,p,t):
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    out=dict(threshold=float(t),n=len(y),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),specificity=tn/(tn+fp),f1=f1_score(y,pred,zero_division=0),auroc=roc_auc_score(y,p),brier=brier_score_loss(y,p),nll=log_loss(y,np.clip(p,1e-7,1-1e-7)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
    return out,pred

audit={'files':{},'alignment':{},'scope_warning':'Stage 2 CSVs contain only the 1,892 ground-truth Grade 1+ subset. They cannot by themselves produce full-cohort Hard Cascade or Soft Product. Full-cohort Stage 2 inference (N=7,026 per seed) is required.'}
loaded={}
for st,expected in [(1,7026),(2,1892)]:
    for s in SEEDS:
        p,d=load(st,s); loaded[(st,s)]=d
        audit['files'][p.name]={'rows':len(d),'unique_images':int(d.image.nunique()),'sha256':sha256(p),'expected_rows':expected,'pass':len(d)==expected}
    base=loaded[(st,42)]
    for s in [1234,2025]:
        x=loaded[(st,s)]
        checks={c:bool(base[c].equals(x[c])) for c in META+['y_true']}
        audit['alignment'][f'stage{st}_42_vs_{s}']=checks
        if not all(checks.values()): raise ValueError(f'Stage {st}: metadata mismatch seed42 vs {s}: {checks}')

results={}
for st in [1,2]:
    base=loaded[(st,42)][META+['y_true']].copy()
    for s in SEEDS: base[f'prob_seed{s}']=loaded[(st,s)]['probability'].to_numpy()
    base['prob_mean_3seed']=base[[f'prob_seed{s}' for s in SEEDS]].mean(axis=1)
    y=base.y_true.to_numpy(dtype=int); p=base.prob_mean_3seed.to_numpy(float)
    t=exact_f1_threshold(y,p); m,pred=metrics(y,p,t); base['prediction_mean_3seed']=pred
    grade={}
    for g in sorted(base.dr_grade.unique()):
        q=base.dr_grade.eq(g)
        grade[str(int(g))]={'n':int(q.sum()),'positive_rate':float(pred[q].mean())}
    pat=base.assign(pred=pred).groupby('patient_id',as_index=False).agg(y_true=('y_true','max'),prediction=('pred','max'))
    pos=pat.y_true.eq(1); m['patient_n']=len(pat); m['patient_recall']=float(pat.loc[pos,'prediction'].mean()); m['patient_fn']=int((pat.loc[pos,'prediction']==0).sum()); m['grades']=grade
    results[f'stage{st}']=m
    base.to_csv(OUT/f'swinv2_mv_stage{st}_3seed_mean_validation_predictions.csv',index=False)

with open(OUT/'INPUT_ALIGNMENT_AUDIT.json','w',encoding='utf-8') as f: json.dump(audit,f,ensure_ascii=False,indent=2)
with open(OUT/'STAGE1_STAGE2_3SEED_MEAN_RESULTS.json','w',encoding='utf-8') as f: json.dump(results,f,ensure_ascii=False,indent=2)
summary=pd.DataFrame([{**{'stage':k},**{x:v for x,v in m.items() if x!='grades'}} for k,m in results.items()])
summary.to_csv(OUT/'STAGE1_STAGE2_3SEED_MEAN_SUMMARY.csv',index=False)
print(json.dumps({'decision':'PASS_STANDALONE_STAGE_ENSEMBLES','output':str(OUT.resolve()),'results':results,'next_required':'Generate Stage 2 probabilities on all 7,026 Validation images for each seed before Hard Cascade and Soft Product.'},ensure_ascii=False,indent=2))
