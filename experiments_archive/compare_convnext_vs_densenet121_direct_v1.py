from __future__ import annotations
import json, math, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix
from scipy.stats import spearmanr, pearsonr, binomtest

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'/'convnext_vs_d121_direct_s42_paired_v1'
OUT.mkdir(parents=True,exist_ok=True)
CONV=ROOT/'outputs_convnext_direct_s42_recovery_full_v1'/'best_f1_validation_predictions_with_metadata.csv'
D121_NAME='D121_DIRECT_S42_BESTF1_VALIDATION.csv'
SEED=42; N_BOOT=2000

def find_one(name):
    hits=[p for p in ROOT.rglob(name) if 'analysis/convnext_vs_d121' not in str(p).replace('\\','/')]
    if len(hits)!=1: raise RuntimeError(f'Expected exactly one {name}, found {len(hits)}: {hits[:10]}')
    return hits[0]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def pick(df,names):
    low={c.lower():c for c in df.columns}
    for n in names:
        if n.lower() in low:return low[n.lower()]
    return None
def normalize(path,label):
    d=pd.read_csv(path)
    mp={
      'patient_id':pick(d,['patient_id','patient','patientid']),
      'eye':pick(d,['eye','laterality','side']),
      'dr_grade':pick(d,['dr_grade','grade','level']),
      'image_name':pick(d,['image_name','filename','file_name','name']),
      'image_path':pick(d,['image_path','path','filepath']),
      'y_true':pick(d,['y_true','target','label','direct_target_geq2']),
      'y_prob':pick(d,['y_prob','prob','probability','positive_probability','pred_prob']),
      'validation_order':pick(d,['validation_order','row_index','index'])}
    if not mp['y_true'] or not mp['y_prob']: raise KeyError(f'{label}: missing y_true/y_prob; columns={list(d.columns)}')
    out=pd.DataFrame()
    for k,c in mp.items():
        if c: out[k]=d[c]
    if 'validation_order' not in out: out['validation_order']=np.arange(len(out))
    out['y_true']=pd.to_numeric(out.y_true,errors='raise').astype(int)
    out['y_prob']=pd.to_numeric(out.y_prob,errors='raise').astype(float)
    if 'patient_id' in out: out['patient_id']=out.patient_id.astype(str)
    if 'dr_grade' in out: out['dr_grade']=pd.to_numeric(out.dr_grade,errors='coerce')
    return out,mp

def best_thr(y,p):
    order=np.argsort(-p,kind='mergesort'); ys=y[order]; ps=p[order]
    tp=np.cumsum(ys); fp=np.cumsum(1-ys); fn=ys.sum()-tp
    f=2*tp/(2*tp+fp+fn)
    ends=np.r_[np.where(ps[:-1]!=ps[1:])[0],len(ps)-1]
    j=ends[np.argmax(f[ends])]
    return float(ps[j]),float(f[j])
def metrics(y,p,t):
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'n':len(y),'threshold':t,'accuracy':(tp+tn)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,
      'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,
      'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':roc_auc_score(y,p),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def main():
    if not CONV.exists(): raise FileNotFoundError(CONV)
    dpath=find_one(D121_NAME)
    c,cm=normalize(CONV,'ConvNeXt'); d,dm=normalize(dpath,'DenseNet121')
    # alignment priority image_name, then validation_order
    key='image_name' if 'image_name' in c and 'image_name' in d and c.image_name.notna().all() and d.image_name.notna().all() else 'validation_order'
    if c[key].duplicated().any() or d[key].duplicated().any(): raise RuntimeError(f'Duplicate alignment key: {key}')
    keep_meta=[x for x in ['patient_id','eye','dr_grade','image_name','image_path','y_true'] if x in c]
    C=c[[key]+[x for x in keep_meta if x!=key]+['y_prob']].rename(columns={'y_prob':'p_conv','y_true':'y_conv'})
    D=d[[key,'y_true','y_prob']].rename(columns={'y_prob':'p_d121','y_true':'y_d121'})
    a=C.merge(D,on=key,how='inner',validate='one_to_one')
    if len(a)!=7026 or len(c)!=7026 or len(d)!=7026: raise RuntimeError(f'Alignment count failure conv={len(c)} d121={len(d)} aligned={len(a)}')
    if not np.array_equal(a.y_conv.to_numpy(),a.y_d121.to_numpy()): raise RuntimeError('y_true mismatch after alignment')
    a=a.rename(columns={'y_conv':'y_true'}).drop(columns='y_d121')
    y=a.y_true.to_numpy(int); pc=a.p_conv.to_numpy(float); pd1=a.p_d121.to_numpy(float)
    tc,_=best_thr(y,pc); td,_=best_thr(y,pd1)
    mc=metrics(y,pc,tc); md=metrics(y,pd1,td)
    yc=(pc>=tc).astype(int); yd=(pd1>=td).astype(int)
    # paired correctness and exact McNemar
    cc=(yc==y); cd=(yd==y); conv_only=int((cc&~cd).sum()); d_only=int((cd&~cc).sum())
    mcn=float(binomtest(min(conv_only,d_only),conv_only+d_only,.5).pvalue) if conv_only+d_only else 1.0
    # correction/harm relative D121
    pos=y==1; neg=y==0
    corr_fn=int((pos&(yd==0)&(yc==1)).sum()); harm_fn=int((pos&(yd==1)&(yc==0)).sum())
    corr_fp=int((neg&(yd==1)&(yc==0)).sum()); harm_fp=int((neg&(yd==0)&(yc==1)).sum())
    double_fn=int((pos&(yc==0)&(yd==0)).sum()); double_fp=int((neg&(yc==1)&(yd==1)).sum())
    pear=float(pearsonr(pc,pd1).statistic); spear=float(spearmanr(pc,pd1).statistic)
    # grade and patient
    grade_rows=[]
    if 'dr_grade' in a:
      for g,z in a.groupby('dr_grade',dropna=True):
        z=z.copy(); yy=z.y_true.to_numpy(int)
        grade_rows.append({'grade':int(g),'n':len(z),'conv_positive_rate':float((z.p_conv>=tc).mean()),'d121_positive_rate':float((z.p_d121>=td).mean()),'delta_pp':100*float((z.p_conv>=tc).mean()-(z.p_d121>=td).mean())})
    patient_rows={}
    if 'patient_id' in a:
      pats=a.groupby('patient_id').agg(y=('y_true','max'),pc=('p_conv','max'),pd=('p_d121','max'))
      patient_rows['conv']=metrics(pats.y.to_numpy(),pats.pc.to_numpy(),tc)
      patient_rows['d121']=metrics(pats.y.to_numpy(),pats.pd.to_numpy(),td)
      cnt=a.groupby('patient_id').y_true.sum(); uni=cnt[cnt==1].index; bil=cnt[cnt>=2].index
      for name,ids in [('unilateral',uni),('bilateral',bil)]:
        z=pats.loc[pats.index.intersection(ids)]
        patient_rows[name]={'n':len(z),'conv_recall':float((z.pc>=tc).mean()),'d121_recall':float((z.pd>=td).mean()),'delta_pp':100*float((z.pc>=tc).mean()-(z.pd>=td).mean())}
    # patient cluster paired bootstrap
    if 'patient_id' not in a: raise RuntimeError('patient_id required for primary bootstrap')
    groups={pid:g.index.to_numpy() for pid,g in a.groupby('patient_id')}; pids=np.array(list(groups)); rng=np.random.default_rng(SEED)
    boots=[]
    for _ in range(N_BOOT):
      sample=rng.choice(pids,len(pids),replace=True); idx=np.concatenate([groups[x] for x in sample]); z=a.loc[idx]
      yy=z.y_true.to_numpy(int); p1=z.p_conv.to_numpy(); p2=z.p_d121.to_numpy()
      # thresholds fixed from original validation to assess paired uncertainty, not re-optimized
      m1=metrics(yy,p1,tc); m2=metrics(yy,p2,td)
      g2=z[z.dr_grade==2] if 'dr_grade' in z else z.iloc[0:0]
      r21=float((g2.p_conv>=tc).mean()) if len(g2) else np.nan; r22=float((g2.p_d121>=td).mean()) if len(g2) else np.nan
      pats=z.groupby('patient_id').agg(y=('y_true','max'),pc=('p_conv','max'),pd=('p_d121','max'))
      pr1=float(((pats.pc>=tc)&(pats.y==1)).sum()/max((pats.y==1).sum(),1)); pr2=float(((pats.pd>=td)&(pats.y==1)).sum()/max((pats.y==1).sum(),1))
      boots.append([m1['f1']-m2['f1'],m1['auroc']-m2['auroc'],m1['recall']-m2['recall'],r21-r22,pr1-pr2])
    B=np.array(boots); names=['delta_f1','delta_auroc','delta_recall','delta_grade2_recall','delta_patient_recall']
    bs={n:{'mean':float(np.nanmean(B[:,i])),'ci95':[float(np.nanquantile(B[:,i],.025)),float(np.nanquantile(B[:,i],.975))],'p_two_sided':float(2*min(np.mean(B[:,i]<=0),np.mean(B[:,i]>=0)))} for i,n in enumerate(names)}
    summary={'decision':'COMPARISON_COMPLETE','alignment_key':key,'n':len(a),'convnext':mc,'densenet121':md,
      'delta_conv_minus_d121':{k:mc[k]-md[k] for k in ['accuracy','precision','recall','specificity','f1','auroc']},
      'correlation':{'pearson':pear,'spearman':spear},'mcnemar':{'conv_only_correct':conv_only,'d121_only_correct':d_only,'p_exact':mcn},
      'error_complementarity':{'conv_corrects_d121_fn':corr_fn,'conv_harms_d121_tp_to_fn':harm_fn,'conv_corrects_d121_fp':corr_fp,'conv_harms_d121_tn_to_fp':harm_fp,'double_fn':double_fn,'double_fp':double_fp},
      'grade':grade_rows,'patient':patient_rows,'bootstrap':bs,
      'lineage':{'conv_path':str(CONV),'conv_sha256':sha(CONV),'d121_path':str(dpath),'d121_sha256':sha(dpath),'conv_columns':cm,'d121_columns':dm,'protected_test_access':False}}
    a.assign(pred_conv=yc,pred_d121=yd,conv_correct=cc,d121_correct=cd).to_csv(OUT/'aligned_predictions.csv',index=False)
    pd.DataFrame(grade_rows).to_csv(OUT/'grade_comparison.csv',index=False)
    pd.DataFrame(B,columns=names).to_csv(OUT/'patient_clustered_bootstrap_deltas.csv',index=False)
    (OUT/'comparison_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
