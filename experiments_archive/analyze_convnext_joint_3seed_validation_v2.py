from pathlib import Path
import argparse, hashlib, json, re
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, brier_score_loss, log_loss

SEEDS=(42,1234,2025)

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def read_json(p):
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return None

def metadata_seed(folder):
    for name in ['RUN_COMPLETE.json','best_f1_metrics.json','config.json','protocol_lock.json']:
        p=folder/name
        if p.exists():
            x=read_json(p)
            if isinstance(x,dict):
                vals=[]
                vals.append(x.get('seed'))
                if isinstance(x.get('config'),dict): vals.append(x['config'].get('seed'))
                for v in vals:
                    try:
                        if v is not None:return int(v)
                    except Exception: pass
    return None

def folder_seed_hint(p):
    s=str(p).lower()
    for seed in SEEDS:
        patterns=[rf'(^|[^0-9])s{seed}([^0-9]|$)',rf'(^|[^0-9])seed[_-]?{seed}([^0-9]|$)']
        if any(re.search(q,s) for q in patterns): return seed
    return None

def inspect_candidate(p):
    try:
        d=pd.read_csv(p,nrows=3)
    except Exception:
        return None
    cols={c.lower() for c in d.columns}
    prob_ok=bool(cols & {'p_ge2','prob_ge2','ge2_prob','y_prob','probability'})
    label_ok=bool(cols & {'y_true','label','target','ge2_target','direct_target_geq2'})
    return {'path':p,'prob_ok':prob_ok,'label_ok':label_ok,'columns':list(d.columns)}

def find_files(root):
    all_csv=[]
    for p in root.rglob('best_f1_validation_predictions.csv'):
        info=inspect_candidate(p)
        if info and info['prob_ok'] and info['label_ok']:
            all_csv.append(info)
    # Also accept the exported S42 B8W2 filename used in the earlier audit.
    for p in root.rglob('*B8W2*BESTF1*VALIDATION*.csv*'):
        info=inspect_candidate(p)
        if info and info['prob_ok'] and info['label_ok'] and all(str(p)!=str(z['path']) for z in all_csv):
            all_csv.append(info)
    assigned={}
    inventory=[]
    for info in all_csv:
        p=info['path']; seed=metadata_seed(p.parent)
        source='metadata'
        if seed is None:
            seed=folder_seed_hint(p)
            source='path_hint'
        inventory.append({'path':str(p),'detected_seed':seed,'detection_source':source if seed else 'unresolved','columns':info['columns']})
        if seed in SEEDS:
            assigned.setdefault(seed,[]).append(p)
    missing=[s for s in SEEDS if s not in assigned]
    ambiguous={s:v for s,v in assigned.items() if len(v)!=1}
    if missing or ambiguous:
        msg=['Prediction-file auto-detection failed.','MISSING='+str(missing),'AMBIGUOUS='+str({k:[str(x) for x in v] for k,v in ambiguous.items()}),'CANDIDATES:']
        msg += [json.dumps(x,ensure_ascii=False) for x in inventory]
        raise RuntimeError('\n'.join(msg))
    return {s:assigned[s][0] for s in SEEDS},inventory

def pick(df,names,required=True):
    low={c.lower():c for c in df.columns}
    for n in names:
        if n.lower() in low:return low[n.lower()]
    if required:raise KeyError(f'missing columns {names}; available={list(df.columns)}')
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
    pp=np.clip(p,1e-7,1-1e-7)
    return dict(threshold=float(t),n=int(len(y)),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),specificity=tn/(tn+fp),f1=f1_score(y,pred,zero_division=0),auroc=roc_auc_score(y,p),brier=brier_score_loss(y,p),nll=log_loss(y,pp,labels=[0,1]),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default=r'C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView')
    ap.add_argument('--out',default='analysis_convnext_joint_b8w2_3seed_validation_v2')
    a=ap.parse_args(); root=Path(a.root); out=root/a.out; out.mkdir(parents=True,exist_ok=True)
    files,inventory=find_files(root)
    frames=[]; audit=[]
    for s in SEEDS:
        p=files[s]; d=pd.read_csv(p)
        y=pick(d,['y_true','label','target','ge2_target','direct_target_geq2'])
        p2=pick(d,['p_ge2','prob_ge2','ge2_prob','y_prob','probability'])
        p1=pick(d,['p_ge1','prob_ge1','ge1_prob'],False)
        ids=[c for c in ['manifest_row','image_name','image_path','patient_id','eye','dr_grade'] if c in d.columns]
        if not ids:raise RuntimeError(f'No alignment identifiers in {p}')
        use=ids+[y,p2]+([p1] if p1 else [])
        x=d[use].copy().rename(columns={y:'y_true',p2:f'p_ge2_s{s}',**({p1:f'p_ge1_s{s}'} if p1 else {})})
        frames.append(x); audit.append(dict(seed=s,path=str(p),sha256=sha256(p),rows=len(d),columns=list(d.columns)))
    keys=[c for c in ['manifest_row','image_name','image_path','patient_id','eye','dr_grade'] if all(c in f.columns for f in frames)]
    base=frames[0]
    for f in frames[1:]:base=base.merge(f,on=keys+['y_true'],how='inner',validate='one_to_one')
    if any(len(base)!=len(f) for f in frames):raise RuntimeError(f'Alignment failed: merged={len(base)}, inputs={[len(f) for f in frames]}')
    base['p_ge2_mean']=base[[f'p_ge2_s{s}' for s in SEEDS]].mean(axis=1)
    p1cols=[f'p_ge1_s{s}' for s in SEEDS if f'p_ge1_s{s}' in base]
    if len(p1cols)==3:base['p_ge1_mean']=base[p1cols].mean(axis=1)
    y=base.y_true.to_numpy(int); p=base.p_ge2_mean.to_numpy(float); t=exact_threshold(y,p); m=metrics(y,p,t)
    base['y_pred_ge2']=(p>=t).astype(int)
    base.to_csv(out/'CONVNEXT_JOINT_B8W2_3SEED_MEAN_VALIDATION.csv',index=False)
    pd.DataFrame([m]).to_csv(out/'CONVNEXT_JOINT_B8W2_3SEED_VALIDATION_METRICS.csv',index=False)
    lock=dict(system='ConvNeXt V2-Base Joint Cumulative Ordinal B8W2',seeds=list(SEEDS),aggregation='equal arithmetic raw probability mean',selection_data='validation only',threshold_policy='exact_unique_F1_then_recall_then_lower_threshold',t_final_raw=t,internal_test_threshold_tuning=False,metrics=m,input_audit=audit,alignment_keys=keys,candidate_inventory=inventory)
    (out/'CONVNEXT_JOINT_B8W2_3SEED_THRESHOLD_LOCK.json').write_text(json.dumps(lock,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(lock,indent=2,ensure_ascii=False)); print('OUTPUT:',out)
if __name__=='__main__':main()
