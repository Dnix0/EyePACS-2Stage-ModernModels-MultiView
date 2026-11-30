from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss
from scipy.stats import binomtest


def find_one(root: Path, names):
    hits=[]
    for name in names:
        hits += list(root.rglob(name))
    hits=sorted(set(hits))
    if len(hits)!=1:
        raise FileNotFoundError(f'Expected exactly one of {names}, found {len(hits)}: {hits[:20]}')
    return hits[0]

def load_standard(path: Path, prefix: str):
    x=pd.read_csv(path)
    rename={'y_true':'y','y_true_final':'y','y_prob':f'{prefix}_prob','direct_prob':f'{prefix}_prob','stage1_prob':f'{prefix}_prob','stage2_prob':f'{prefix}_prob'}
    x=x.rename(columns=rename)
    keys=['manifest_row','image_name','patient_id','eye','dr_grade']
    ycol='y' if 'y' in x else None
    pcol=f'{prefix}_prob'
    if pcol not in x: raise ValueError(f'{path}: probability column not found; columns={list(x.columns)}')
    keep=keys+([ycol] if ycol else [])+[pcol]
    return x[keep].copy()

def metric(y,pred,prob=None):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    o={'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp),'recall':tp/(tp+fn),'specificity':tn/(tn+fp),'f1':2*tp/(2*tp+fp+fn),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
    if prob is not None: o.update(auroc=roc_auc_score(y,prob),pr_auc=average_precision_score(y,prob),brier=brier_score_loss(y,prob))
    return o

def select_thr(y,p):
    best=None
    for t in np.arange(.01,1,.01):
        pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); f=2*tp/(2*tp+fp+fn)
        key=(f,-abs(t-.5),-t)
        if best is None or key>best[0]: best=(key,float(t))
    return best[1]

def bootstrap(df, cols, n_boot=5000, seed=42):
    codes,_=pd.factorize(df.patient_id.astype(str)); n=codes.max()+1; y=df.y.to_numpy(); cont=np.zeros((2,n,4),int)
    for mi,col in enumerate(cols):
        p=df[col].to_numpy()
        masks=[(y==0)&(p==0),(y==0)&(p==1),(y==1)&(p==0),(y==1)&(p==1)]
        for j,m in enumerate(masks): cont[mi,:,j]=np.bincount(codes,weights=m.astype(int),minlength=n)
    def f(z):
        tn,fp,fn,tp=z
        return np.array([(tn+tp)/z.sum(),tp/(tp+fp),tp/(tp+fn),tn/(tn+fp),2*tp/(2*tp+fp+fn)])
    rng=np.random.default_rng(seed); out=np.empty((n_boot,5))
    for i in range(n_boot):
        s=rng.integers(0,n,n); out[i]=f(cont[1,s].sum(0))-f(cont[0,s].sum(0))
    return {k:{'lo':float(np.quantile(out[:,i],.025)),'hi':float(np.quantile(out[:,i],.975))} for i,k in enumerate(['accuracy','precision','recall','specificity','f1'])}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default=r'C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView'); ap.add_argument('--out',default='outputs_original3_protocol_matched_s42_v1'); a=ap.parse_args()
    root=Path(a.root); out=root/a.out; out.mkdir(parents=True,exist_ok=True)
    files={
      'd_direct':find_one(root,['D121_DIRECT_S42_BESTF1_VALIDATION.csv']),
      'd_s1':find_one(root,['D121_STAGE1_S42_BESTF1_VALIDATION.csv']),
      'd_s2':find_one(root,['D121_STAGE2_S42_FULL_VALIDATION_INFERENCE.csv']),
      'r_direct':find_one(root,['RESNET50_DIRECT_S42_BESTF1_VALIDATION.csv']),
      'r_s1':find_one(root,['RESNET50_STAGE1_S42_BESTF1_VALIDATION.csv']),
      'r_s2':find_one(root,['RESNET50_STAGE2_S42_FULL_VALIDATION_INFERENCE.csv']),
      'e_direct':find_one(root,['EFFB3_DIRECT_S42_BESTF1_VALIDATION.csv']),
      'e_s1':find_one(root,['EFFB3_STAGE1_S42_BESTF1_VALIDATION.csv']),
      'e_s2':find_one(root,['EFFB3_STAGE2_S42_FULL_VALIDATION_INFERENCE.csv']),
    }
    task_frames={}
    for task in ['direct','s1','s2']:
        parts=[]
        for model in ['d','r','e']:
            p=files[f'{model}_{task}']; x=pd.read_csv(p)
            prob={'direct':['y_prob','direct_prob'],'s1':['y_prob','stage1_prob'],'s2':['stage2_prob','y_prob']}[task]
            pc=next((c for c in prob if c in x.columns),None)
            if pc is None: raise ValueError(f'{p}: no probability column')
            keys=['manifest_row','image_name','patient_id','eye','dr_grade']
            z=x[keys+[pc]].rename(columns={pc:f'{model}_prob'})
            parts.append(z)
        m=parts[0]
        for z in parts[1:]: m=m.merge(z,on=['manifest_row','image_name','patient_id','eye','dr_grade'],validate='one_to_one')
        if len(m)!=7026 or m.manifest_row.duplicated().any(): raise ValueError(f'{task}: alignment failure')
        m[f'{task}_prob']=(m.d_prob+m.r_prob+m.e_prob)/3
        task_frames[task]=m
    M=task_frames['direct'].merge(task_frames['s1'][['manifest_row','s1_prob']],on='manifest_row').merge(task_frames['s2'][['manifest_row','s2_prob']],on='manifest_row')
    M['y']=(M.dr_grade>=2).astype(int); y1=(M.dr_grade>=1).astype(int); elig=M.dr_grade>=1
    td=select_thr(M.y,M.direct_prob); t1=select_thr(y1,M.s1_prob); t2=select_thr((M.loc[elig,'dr_grade']>=2).astype(int),M.loc[elig,'s2_prob'])
    M['direct_pred']=(M.direct_prob>=td).astype(int); M['s1_pred']=(M.s1_prob>=t1).astype(int); M['s2_pred']=(M.s2_prob>=t2).astype(int); M['cascade_pred']=(M.s1_pred&M.s2_pred)
    md=metric(M.y,M.direct_pred,M.direct_prob); mc=metric(M.y,M.cascade_pred)
    ci=bootstrap(M,['direct_pred','cascade_pred']); b=int(((M.direct_pred==M.y)&(M.cascade_pred!=M.y)).sum()); c=int(((M.direct_pred!=M.y)&(M.cascade_pred==M.y)).sum())
    P=M.groupby(M.patient_id.astype(str)).agg(y=('y','max'),direct=('direct_pred','max'),cascade=('cascade_pred','max'),pos=('y','sum'))
    uni=P[(P.y==1)&(P.pos==1)]
    grades=[]
    for g,x in M.groupby('dr_grade'): grades.append({'grade':int(g),'n':len(x),'direct_positive_rate':float(x.direct_pred.mean()),'cascade_positive_rate':float(x.cascade_pred.mean()),'stage1_pass':float(x.s1_pred.mean()),'stage2_positive':float(x.s2_pred.mean())})
    result={'decision':'PENDING_RULE_BASED_INTERPRETATION','thresholds':{'direct':td,'stage1':t1,'stage2':t2},'direct':md,'real_cascade':mc,'delta':{k:mc[k]-md[k] for k in ['accuracy','precision','recall','specificity','f1']},'patient_cluster_bootstrap_5000_95ci':ci,'mcnemar_exact':{'direct_correct_cascade_wrong':b,'direct_wrong_cascade_correct':c,'p':float(binomtest(min(b,c),b+c,.5).pvalue)},'error_propagation':{'stage1_blocking_fn':int(((M.dr_grade>=2)&(M.s1_pred==0)).sum()),'stage2_fn_after_pass':int(((M.dr_grade>=2)&(M.s1_pred==1)&(M.s2_pred==0)).sum()),'grade0_final_fp':int(((M.dr_grade==0)&(M.cascade_pred==1)).sum()),'grade1_final_fp':int(((M.dr_grade==1)&(M.cascade_pred==1)).sum())},'patient_level':{'n':len(P),'direct':metric(P.y,P.direct),'cascade':metric(P.y,P.cascade),'unilateral_n':len(uni),'direct_unilateral_recall':float(uni.direct.mean()),'cascade_unilateral_recall':float(uni.cascade.mean())},'grade_detail':grades,'source_files':{k:str(v) for k,v in files.items()}}
    (out/'ORIGINAL3_S42_PROTOCOL_MATCHED_FINAL_ANALYSIS.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    M.to_csv(out/'ORIGINAL3_S42_PROTOCOL_MATCHED_ALIGNED_PREDICTIONS.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([{'task':'direct','threshold':td},{'task':'stage1','threshold':t1},{'task':'stage2','threshold':t2}]).to_csv(out/'ORIGINAL3_S42_TASK_THRESHOLDS.csv',index=False)
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
