from pathlib import Path
import json, math
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parent
DIRECT=ROOT/'outputs_convnext_direct_s42_recovery_full_v1'/'best_f1_validation_predictions_with_metadata.csv'
STAGE1=ROOT/'outputs_convnext_stage1_s42_recovery_full_v1'/'best_f1_stage1_validation_predictions_with_metadata.csv'
STAGE2=ROOT/'outputs_convnext_stage2_s42_recovery_full_v1'/'best_f1_stage2_validation_predictions_with_metadata.csv'
OUT=ROOT/'analysis_convnext_s42_direct_vs_twostage_final_v1'
OUT.mkdir(exist_ok=True)
TD, T1, T2 = 0.042, 0.16, 0.11
BOOT=2000; SEED=20261005

def load(path,prob_name):
    if not path.exists(): raise FileNotFoundError(path)
    d=pd.read_csv(path)
    need=['patient_id','dr_grade','image_name','y_prob']
    miss=[x for x in need if x not in d.columns]
    if miss: raise ValueError(f'{path}: missing {miss}')
    d=d.copy(); d['patient_id']=d.patient_id.astype(str); d['image_name']=d.image_name.astype(str)
    if d.image_name.duplicated().any(): raise ValueError(f'{path}: duplicate image_name')
    return d.rename(columns={'y_prob':prob_name})

d=load(DIRECT,'p_direct'); s1=load(STAGE1,'p_stage1'); s2=load(STAGE2,'p_stage2')
base_cols=['image_name','patient_id','dr_grade']
# strict alignment metadata audit
m=d.merge(s1[['image_name','patient_id','dr_grade','p_stage1']],on='image_name',suffixes=('','_s1'),validate='one_to_one')
m=m.merge(s2[['image_name','patient_id','dr_grade','p_stage2']],on='image_name',suffixes=('','_s2'),validate='one_to_one')
if len(m)!=7026: raise ValueError(f'aligned N={len(m)}, expected 7026')
for c in ['patient_id_s1','patient_id_s2']:
    if c in m and not (m[c].astype(str)==m.patient_id.astype(str)).all(): raise ValueError(f'{c} mismatch')
for c in ['dr_grade_s1','dr_grade_s2']:
    if c in m and not (m[c].astype(int)==m.dr_grade.astype(int)).all(): raise ValueError(f'{c} mismatch')
y=(m.dr_grade>=2).astype(int).to_numpy()
m['y_true']=y
m['pred_direct']=(m.p_direct>=TD).astype(int)
m['stage1_pass']=(m.p_stage1>=T1).astype(int)
m['stage2_positive']=(m.p_stage2>=T2).astype(int)
m['pred_hard']=(m.stage1_pass & m.stage2_positive).astype(int)
m['p_soft']=m.p_stage1*m.p_stage2
# one pre-fixed combination, choose its validation F1 threshold by the same rule
ths=np.unique(m.p_soft.to_numpy())
best=(-1,None)
for t in ths:
    pr=(m.p_soft.to_numpy()>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pr,labels=[0,1]).ravel()
    f=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
    if f>best[0]: best=(f,float(t))
TS=best[1]; m['pred_soft']=(m.p_soft>=TS).astype(int)
# oracle stage2: true eligible grade>=1 gate
m['pred_oracle']=((m.dr_grade>=1)&(m.p_stage2>=T2)).astype(int)

def metric(y,pred,score=None):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'n':len(y),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
      'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else None,
      'recall':tp/(tp+fn) if tp+fn else None,'specificity':tn/(tn+fp) if tn+fp else None,
      'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
      'auroc':roc_auc_score(y,score) if score is not None else None}
methods={'Direct':('pred_direct','p_direct'),'Oracle Stage2':('pred_oracle','p_stage2'),'Real Hard Cascade':('pred_hard',None),'Soft Product':('pred_soft','p_soft')}
summary={k:metric(y,m[p].to_numpy(),m[s].to_numpy() if s else None) for k,(p,s) in methods.items()}
# grade recalls/positive rates
rows=[]
for g in range(5):
    z=m.dr_grade.eq(g).to_numpy()
    for name,(pc,_) in methods.items():
        rows.append({'method':name,'grade':g,'n':int(z.sum()),'positive_rate':float(m.loc[z,pc].mean())})
grade=pd.DataFrame(rows)
# patient max decisions and safety categories
pat=m.groupby('patient_id').agg(y_true=('y_true','max'),n_pos_eyes=('y_true','sum'),direct=('pred_direct','max'),hard=('pred_hard','max'),soft=('pred_soft','max'),oracle=('pred_oracle','max')).reset_index()
pat_methods={'Direct':'direct','Oracle Stage2':'oracle','Real Hard Cascade':'hard','Soft Product':'soft'}
patient_summary={k:metric(pat.y_true.to_numpy(),pat[v].to_numpy()) for k,v in pat_methods.items()}
for k,v in pat_methods.items():
    for label,mask in [('unilateral',pat.n_pos_eyes==1),('bilateral',pat.n_pos_eyes>=2)]:
        patient_summary[k][label+'_n']=int(mask.sum()); patient_summary[k][label+'_recall']=float(pat.loc[mask,v].mean())
# error propagation among referable images
pos=m.y_true.eq(1)
flow={
 'referable_n':int(pos.sum()),
 'stage1_dropout_n':int((pos & m.stage1_pass.eq(0)).sum()),
 'stage1_dropout_grade2_n':int((m.dr_grade.eq(2)&m.stage1_pass.eq(0)).sum()),
 'stage2_fn_after_stage1_n':int((pos&m.stage1_pass.eq(1)&m.stage2_positive.eq(0)).sum()),
 'hard_cascade_fn_n':int((pos&m.pred_hard.eq(0)).sum()),
 'oracle_stage2_fn_n':int((pos&m.pred_oracle.eq(0)).sum())}
# correction/harm relative Direct
pairs={}
for name,pc in [('Real Hard Cascade','pred_hard'),('Soft Product','pred_soft')]:
    corr=int(((m.pred_direct==0)&(m[pc]==1)&(m.y_true==1)).sum()+((m.pred_direct==1)&(m[pc]==0)&(m.y_true==0)).sum())
    harm=int(((m.pred_direct==1)&(m[pc]==0)&(m.y_true==1)).sum()+((m.pred_direct==0)&(m[pc]==1)&(m.y_true==0)).sum())
    b=int(((m.pred_direct==1)&(m[pc]==0)).sum()); c=int(((m.pred_direct==0)&(m[pc]==1)).sum())
    pairs[name]={'correction_n':corr,'harm_n':harm,'net_correction_n':corr-harm,'direct_only_positive_n':b,'candidate_only_positive_n':c,'mcnemar_exact_p':float(binomtest(min(b,c),b+c,.5).pvalue) if b+c else 1.0}
# patient clustered bootstrap metric differences
rng=np.random.default_rng(SEED); ids=pat.patient_id.to_numpy(); groups={pid:m.index[m.patient_id==pid].to_numpy() for pid in ids}
def allstats(idx,pc):
    yy=m.loc[idx,'y_true'].to_numpy(); pp=m.loc[idx,pc].to_numpy(); return metric(yy,pp)
boot=[]
for _ in range(BOOT):
    samp=rng.choice(ids,len(ids),replace=True); idx=np.concatenate([groups[x] for x in samp])
    a=allstats(idx,'pred_direct')
    for name,pc in [('Real Hard Cascade','pred_hard'),('Soft Product','pred_soft')]:
        b=allstats(idx,pc); boot.append({'rep':_, 'method':name, **{f'delta_{q}':b[q]-a[q] for q in ['f1','recall','specificity','accuracy']}})
boot=pd.DataFrame(boot)
ci=[]
for name,g in boot.groupby('method'):
    for q in ['f1','recall','specificity','accuracy']:
        a=g['delta_'+q].to_numpy(); ci.append({'method':name,'metric':q,'delta':float(a.mean()),'ci_low':float(np.quantile(a,.025)),'ci_high':float(np.quantile(a,.975))})
ci=pd.DataFrame(ci)
# decision
hard=summary['Real Hard Cascade']; direct=summary['Direct']; soft=summary['Soft Product']
decision='PASS' if hard['f1']>direct['f1'] and hard['recall']>=direct['recall'] else ('CONDITIONAL PASS' if max(hard['f1'],soft['f1'])>=direct['f1']-.005 and max(hard['recall'],soft['recall'])>direct['recall'] else 'FAIL / RECONSIDER')
result={'decision':decision,'thresholds':{'direct':TD,'stage1':T1,'stage2':T2,'soft_product':TS},'image_metrics':summary,'patient_metrics':patient_summary,'error_propagation':flow,'paired_changes':pairs,'alignment':{'n':len(m),'patients':m.patient_id.nunique(),'image_unique':not m.image_name.duplicated().any()}}
(OUT/'CONVNEXT_S42_CASCADE_FINAL_ANALYSIS.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
m.to_csv(OUT/'CONVNEXT_S42_ALIGNED_DIRECT_STAGE1_STAGE2.csv',index=False)
pd.DataFrame([{'method':k,**v} for k,v in summary.items()]).to_csv(OUT/'image_metrics.csv',index=False)
pd.DataFrame([{'method':k,**v} for k,v in patient_summary.items()]).to_csv(OUT/'patient_metrics.csv',index=False)
grade.to_csv(OUT/'grade_metrics.csv',index=False); ci.to_csv(OUT/'patient_clustered_bootstrap_ci.csv',index=False)
pd.DataFrame([{'method':k,**v} for k,v in pairs.items()]).to_csv(OUT/'paired_correction_harm_mcnemar.csv',index=False)
print(json.dumps(result,indent=2))
print(f'OUTPUT={OUT}')
