from __future__ import annotations
import json, hashlib, math, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix, brier_score_loss, log_loss
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_maxvit_direct_vs_expmse5_paired_v1'
OUT.mkdir(exist_ok=True)
BOOT_N=int(os.environ.get('BOOTSTRAP_N','5000'))
BOOT_SEED=20261012

DIRECT_CANDIDATES=[
 ROOT/'outputs_maxvit_base384_direct_s42_b8w4_v1'/'best_f1_validation_predictions.csv',
 ROOT/'outputs_maxvit_base384_direct_s42_b8w4_v1'/'best_f1_validation_predictions_with_metadata.csv',
]
DIRECT_METRICS=[
 ROOT/'outputs_maxvit_base384_direct_s42_b8w4_v1'/'best_f1_metrics.json',
 ROOT/'outputs_maxvit_base384_direct_s42_b8w4_v1'/'RUN_COMPLETE.json',
]
EXP_CANDIDATES=[
 ROOT/'outputs_maxvit_joint_expmse5_s42_b8w4_v1'/'best_f1_validation_predictions.csv',
 ROOT/'maxvit_expmse5_s42_validation_predictions.csv',
]
EXP_METRICS=[
 ROOT/'outputs_maxvit_joint_expmse5_s42_b8w4_v1'/'best_f1_metrics.json',
 ROOT/'outputs_maxvit_joint_expmse5_s42_b8w4_v1'/'RUN_COMPLETE.json',
]

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def first(paths):
 for p in paths:
  if p.exists(): return p
 raise FileNotFoundError('None found:\n'+'\n'.join(map(str,paths)))

def norm_eye(x):
 s=str(x).strip().lower()
 return {'l':'left','left':'left','r':'right','right':'right','0':'left','1':'right'}.get(s,s)

def norm_pid(x):
 s=str(x).strip()
 if s.endswith('.0'):
  try: s=str(int(float(s)))
  except: pass
 return s

def extract_threshold(paths, preferred):
 for p in paths:
  if not p.exists(): continue
  j=json.load(open(p,encoding='utf-8'))
  objs=[j, j.get('best',{}), j.get('metrics',{}), j.get('validation',{})]
  for o in objs:
   for k in preferred:
    if isinstance(o,dict) and k in o: return float(o[k]), str(p)
 raise RuntimeError('Threshold not found from '+str(paths))

def choose_col(d, names):
 for n in names:
  if n in d.columns: return n
 raise KeyError(f'None of {names} in columns={list(d.columns)}')

def prep(path, label, prob_names):
 d=pd.read_csv(path)
 pid=choose_col(d,['patient_id','pid'])
 eye=choose_col(d,['eye','eye_norm','laterality'])
 grade=choose_col(d,['dr_grade','y_grade','grade'])
 y=choose_col(d,['y_true','y_ge2','direct_target_geq2','label','target'])
 prob=choose_col(d,prob_names)
 x=pd.DataFrame({
  'patient_id':d[pid].map(norm_pid), 'eye':d[eye].map(norm_eye),
  'dr_grade':pd.to_numeric(d[grade]).astype(int), 'y_true':pd.to_numeric(d[y]).astype(int),
  f'p_{label}':pd.to_numeric(d[prob]).astype(float)
 })
 x['key']=x.patient_id+'|'+x.eye
 if len(x)!=7026 or x.key.duplicated().any() or x.isna().any().any():
  raise RuntimeError(f'{label} integrity failed rows={len(x)} dup={x.key.duplicated().sum()} nan={x.isna().sum().sum()}')
 return x

def metrics(y,p,t):
 pred=(p>=t).astype(int)
 tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 return {'accuracy':float((pred==y).mean()),'precision':float(precision_score(y,pred,zero_division=0)),
 'recall':float(recall_score(y,pred,zero_division=0)),'specificity':float(tn/(tn+fp)),
 'f1':float(f1_score(y,pred,zero_division=0)),'auroc':float(roc_auc_score(y,p)),
 'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])),
 'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def patient_frame(d,pcol):
 rows=[]
 for pid,g in d.groupby('patient_id',sort=False):
  y=int(g.y_true.max()); p=float(g[pcol].max());
  pos_eyes=int(g.y_true.sum())
  rows.append((pid,y,p,pos_eyes))
 return pd.DataFrame(rows,columns=['patient_id','y_true','probability','positive_eyes'])

def stat_vector(d,pdcol,pecol,td,te):
 y=d.y_true.to_numpy(); p0=d[pdcol].to_numpy(); p1=d[pecol].to_numpy()
 md=metrics(y,p0,td); me=metrics(y,p1,te)
 g2=d.dr_grade.to_numpy()==2
 pd0=(p0>=td).astype(int); pe0=(p1>=te).astype(int)
 ptd=patient_frame(d,pdcol); pte=patient_frame(d,pecol)
 # same ordering by groupby source
 mpd=metrics(ptd.y_true.to_numpy(),ptd.probability.to_numpy(),td)
 mpe=metrics(pte.y_true.to_numpy(),pte.probability.to_numpy(),te)
 uni=(ptd.y_true.to_numpy()==1)&(ptd.positive_eyes.to_numpy()==1)
 out={
  'delta_f1':me['f1']-md['f1'],'delta_auroc':me['auroc']-md['auroc'],
  'delta_recall':me['recall']-md['recall'],'delta_specificity':me['specificity']-md['specificity'],
  'delta_fn':me['fn']-md['fn'],'delta_fp':me['fp']-md['fp'],
  'delta_grade2_recall':float(pe0[g2].mean()-pd0[g2].mean()),
  'delta_patient_f1':mpe['f1']-mpd['f1'],'delta_patient_recall':mpe['recall']-mpd['recall'],
  'delta_patient_fn':mpe['fn']-mpd['fn'],
  'delta_unilateral_recall':float((pte.probability.to_numpy()[uni]>=te).mean()-(ptd.probability.to_numpy()[uni]>=td).mean())
 }
 return out,md,me,mpd,mpe,pd0,pe0,ptd,pte

def ci(a):
 a=np.asarray(a,float)
 return {'estimate_mean':float(np.mean(a)),'ci95_low':float(np.quantile(a,.025)),'ci95_high':float(np.quantile(a,.975)),
         'p_two_sided':float(min(1,2*min((a<=0).mean(),(a>=0).mean())))}

direct_path=first(DIRECT_CANDIDATES); exp_path=first(EXP_CANDIDATES)
t_direct,tdsrc=extract_threshold(DIRECT_METRICS,['threshold','val_threshold'])
t_exp,tesrc=extract_threshold(EXP_METRICS,['ge2_threshold','threshold','val_threshold'])
d0=prep(direct_path,'direct',['probability','y_prob','probability_mean'])
d1=prep(exp_path,'expmse',['p_ge2','probability_ge2','y_prob'])
d=d0.merge(d1[['key','dr_grade','y_true','p_expmse']],on='key',suffixes=('','_exp'),validate='one_to_one')
if not (d.dr_grade.eq(d.dr_grade_exp).all() and d.y_true.eq(d.y_true_exp).all()): raise RuntimeError('Target alignment mismatch')
d=d.drop(columns=['dr_grade_exp','y_true_exp'])
point,md,me,mpd,mpe,pred_d,pred_e,ptd,pte=stat_vector(d,'p_direct','p_expmse',t_direct,t_exp)
# correction/harm
corr=(pred_d!=d.y_true.to_numpy())&(pred_e==d.y_true.to_numpy())
harm=(pred_d==d.y_true.to_numpy())&(pred_e!=d.y_true.to_numpy())
g2=d.dr_grade.to_numpy()==2
# mcnemar exact discordant
b=int(((pred_d==d.y_true.to_numpy())&(pred_e!=d.y_true.to_numpy())).sum())
c=int(((pred_d!=d.y_true.to_numpy())&(pred_e==d.y_true.to_numpy())).sum())
mc=float(binomtest(min(b,c),n=b+c,p=.5,alternative='two-sided').pvalue) if b+c else 1.0
# Cluster bootstrap by patient, preserving both eyes and multiplicity
rng=np.random.default_rng(BOOT_SEED)
groups={pid:g.copy() for pid,g in d.groupby('patient_id',sort=False)}
pids=np.array(list(groups),object)
recs=[]
for i in range(BOOT_N):
 sel=rng.choice(pids,size=len(pids),replace=True)
 parts=[]
 for j,pid in enumerate(sel):
  z=groups[pid].copy(); z['patient_id']=z['patient_id']+'#'+str(j); parts.append(z)
 z=pd.concat(parts,ignore_index=True)
 try: v,*_=stat_vector(z,'p_direct','p_expmse',t_direct,t_exp); v['bootstrap']=i; recs.append(v)
 except ValueError: pass
boot=pd.DataFrame(recs)
boot.to_csv(OUT/'paired_patient_cluster_bootstrap.csv',index=False)
ciout={k:ci(boot[k]) for k in point}
# aligned output
d.assign(pred_direct=pred_d,pred_expmse=pred_e,correction=corr.astype(int),harm=harm.astype(int)).to_csv(OUT/'aligned_direct_vs_expmse5_validation.csv',index=False)
summary={
 'protocol':'MAXVIT_DIRECT_VS_EXPMSE5_PAIRED_VALIDATION_V1','decision':'PASS_ANALYSIS_COMPLETE',
 'validation_only':True,'internal_access':False,'external_access':False,'bootstrap_unit':'patient cluster',
 'bootstrap_iterations_requested':BOOT_N,'bootstrap_iterations_valid':len(boot),'bootstrap_seed':BOOT_SEED,
 'inputs':{'direct':{'path':str(direct_path),'sha256':sha(direct_path),'threshold':t_direct,'threshold_source':tdsrc},
           'expmse5':{'path':str(exp_path),'sha256':sha(exp_path),'threshold':t_exp,'threshold_source':tesrc}},
 'alignment_n':len(d),'patients_n':len(pids),'direct_metrics':md,'expmse5_metrics':me,
 'direct_patient_metrics':mpd,'expmse5_patient_metrics':mpe,'point_differences_expmse_minus_direct':point,
 'paired_patient_cluster_bootstrap':ciout,
 'mcnemar':{'direct_correct_expmse_wrong_harm':b,'direct_wrong_expmse_correct_correction':c,'exact_p':mc},
 'correction_harm':{'image_correction':int(corr.sum()),'image_harm':int(harm.sum()),'net_correction':int(corr.sum()-harm.sum()),
                    'grade2_correction':int((corr&g2).sum()),'grade2_harm':int((harm&g2).sum()),
                    'grade2_net':int((corr&g2).sum()-(harm&g2).sum())},
 'interpretation_rule':{'referable_primary':'F1/AUROC paired CI','safety':'Recall, Grade2 recall, FN, patient recall, unilateral recall',
                        'grade1_objective':'not tested by this binary paired analysis; use locked 3-state results'},
 'forbidden': ['threshold reselection','loss-weight search','lambda search','internal-based selection']
}
json.dump(summary,open(OUT/'MAXVIT_DIRECT_VS_EXPMSE5_PAIRED_VALIDATION_ANALYSIS.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
# brief text
with open(OUT/'SUMMARY.txt','w',encoding='utf-8') as f:
 f.write('MaxViT Direct vs exp-MSE5 paired Validation analysis\n')
 f.write(json.dumps({'point':point,'ci':ciout,'mcnemar':summary['mcnemar'],'correction_harm':summary['correction_harm']},ensure_ascii=False,indent=2))
print(json.dumps({'decision':summary['decision'],'output':str(OUT),'alignment_n':len(d),'patients_n':len(pids),'point':point,'mcnemar_p':mc},ensure_ascii=False,indent=2))
