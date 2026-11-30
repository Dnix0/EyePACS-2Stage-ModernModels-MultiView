from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, brier_score_loss, log_loss

SEEDS=(42,1234,2025)

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def find_file(root, seed):
    pats=[f'*s{seed}*b8w2*v3*/best_f1_validation_predictions.csv',
          f'*seed{seed}*b8w2*v3*/best_f1_validation_predictions.csv',
          f'*s{seed}*b8w2*/best_f1_validation_predictions.csv']
    found=[]
    for pat in pats: found += list(root.rglob(pat))
    found=list(dict.fromkeys(found))
    if len(found)!=1:
        raise RuntimeError(f'seed {seed}: expected exactly one prediction CSV, found {len(found)}\n'+'\n'.join(map(str,found)))
    return found[0]

def pick(df, names, required=True):
    low={c.lower():c for c in df.columns}
    for n in names:
        if n.lower() in low:return low[n.lower()]
    if required: raise KeyError(f'missing columns {names}; available={list(df.columns)}')
    return None

def exact_threshold(y,p):
    best=None
    for t in np.unique(p):
        pred=(p>=t).astype(int)
        f=f1_score(y,pred,zero_division=0); r=recall_score(y,pred,zero_division=0)
        key=(f,r,-float(t))
        if best is None or key>best[0]:best=(key,float(t))
    return best[1]

def metrics(y,p,t):
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    eps=1e-7; pp=np.clip(p,eps,1-eps)
    return dict(threshold=float(t),n=int(len(y)),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),specificity=tn/(tn+fp),f1=f1_score(y,pred,zero_division=0),auroc=roc_auc_score(y,p),brier=brier_score_loss(y,p),nll=log_loss(y,pp,labels=[0,1]),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default=r'C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView')
    ap.add_argument('--out',default='analysis_convnext_joint_b8w2_3seed_validation_v1')
    a=ap.parse_args(); root=Path(a.root); out=root/a.out; out.mkdir(parents=True,exist_ok=True)
    frames=[]; audit=[]
    for s in SEEDS:
        p=find_file(root,s); d=pd.read_csv(p)
        y=pick(d,['y_true','label','target','ge2_target','direct_target_geq2'])
        p2=pick(d,['p_ge2','prob_ge2','ge2_prob','y_prob','probability'])
        p1=pick(d,['p_ge1','prob_ge1','ge1_prob'],False)
        ids=[c for c in ['manifest_row','image_name','image_path','patient_id','eye','dr_grade'] if c in d.columns]
        if not ids: raise RuntimeError(f'No alignment identifier columns in {p}')
        x=d[ids+[y,p2]+([p1] if p1 else [])].copy()
        x=x.rename(columns={y:'y_true',p2:f'p_ge2_s{s}',**({p1:f'p_ge1_s{s}'} if p1 else {})})
        frames.append(x); audit.append(dict(seed=s,path=str(p),sha256=sha256(p),rows=len(d),columns=list(d.columns)))
    keys=[c for c in ['manifest_row','image_name','image_path','patient_id','eye','dr_grade'] if all(c in f.columns for f in frames)]
    base=frames[0]
    for f in frames[1:]:
        base=base.merge(f,on=keys+['y_true'],how='inner',validate='one_to_one')
    if len(base)!=len(frames[0]) or any(len(base)!=len(f) for f in frames): raise RuntimeError('Alignment failed: merged row count differs')
    base['p_ge2_mean']=base[[f'p_ge2_s{s}' for s in SEEDS]].mean(axis=1)
    p1cols=[f'p_ge1_s{s}' for s in SEEDS if f'p_ge1_s{s}' in base]
    if len(p1cols)==3: base['p_ge1_mean']=base[p1cols].mean(axis=1)
    y=base.y_true.to_numpy(int); p=base.p_ge2_mean.to_numpy(float); t=exact_threshold(y,p); m=metrics(y,p,t)
    base['y_pred_ge2']=(p>=t).astype(int)
    base.to_csv(out/'CONVNEXT_JOINT_B8W2_3SEED_MEAN_VALIDATION.csv',index=False)
    pd.DataFrame([m]).to_csv(out/'CONVNEXT_JOINT_B8W2_3SEED_VALIDATION_METRICS.csv',index=False)
    lock=dict(system='ConvNeXt V2-Base Joint Cumulative Ordinal B8W2',seeds=list(SEEDS),aggregation='equal arithmetic raw probability mean',selection_data='validation only',threshold_policy='exact_unique_F1_then_recall_then_lower_threshold',t_final_raw=t,internal_test_threshold_tuning=False,metrics=m,input_audit=audit,alignment_keys=keys)
    (out/'CONVNEXT_JOINT_B8W2_3SEED_THRESHOLD_LOCK.json').write_text(json.dumps(lock,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(lock,indent=2,ensure_ascii=False))
    print('OUTPUT:',out)
if __name__=='__main__':main()
