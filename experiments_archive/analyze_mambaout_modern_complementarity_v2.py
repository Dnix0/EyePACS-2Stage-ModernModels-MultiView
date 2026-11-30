from pathlib import Path
import json, hashlib, traceback
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_mambaout_modern_complementarity_v2'; OUT.mkdir(exist_ok=True)
MAMBA=ROOT/'outputs_mambaout_baseplus384_direct_s42_b20w4_v1'/'best_f1_validation_predictions.csv'
MAXVIT=ROOT/'analysis_maxvit_base384_3seed_meanprob_validation_v1'/'MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION.csv'
SWIN=ROOT/'outputs_swinv2_base_direct_s42_b16w2_v1'/'best_f1_validation_predictions.csv'

def norm_eye(v):
 s=str(v).strip().lower()
 return {'l':'left','os':'left','left':'left','r':'right','od':'right','right':'right'}.get(s,s)

def prep(df,name,prob_col,pred_col):
 d=df.copy()
 eye_col='eye' if 'eye' in d.columns else ('eye_norm' if 'eye_norm' in d.columns else None)
 if eye_col is None: raise KeyError(f'{name}: eye/eye_norm missing; columns={list(d.columns)}')
 required=['patient_id','dr_grade','y_true',prob_col,pred_col]
 missing=[c for c in required if c not in d.columns]
 if missing: raise KeyError(f'{name}: missing={missing}; columns={list(d.columns)}')
 d['eye_join']=d[eye_col].map(norm_eye)
 d['patient_join']=d.patient_id.astype(str).str.replace(r'\.0$','',regex=True)
 d['key']=d.patient_join+'|'+d.eye_join
 if d.key.duplicated().any(): raise RuntimeError(f'{name}: duplicate patient-eye key')
 return d[['key','patient_join','eye_join','dr_grade','y_true',prob_col,pred_col]].rename(columns={prob_col:f'prob_{name}',pred_col:f'pred_{name}'})

def pair(a,base,cand):
 y=a.y_true.to_numpy(int); qb=a[f'pred_{base}'].to_numpy(int); qc=a[f'pred_{cand}'].to_numpy(int)
 pb=a[f'prob_{base}'].to_numpy(float); pc=a[f'prob_{cand}'].to_numpy(float)
 cb=qb==y; cc=qc==y
 out={'probability_correlation':float(np.corrcoef(pb,pc)[0,1]),'binary_disagreement':int((qb!=qc).sum()),'binary_disagreement_rate':float((qb!=qc).mean()),'candidate_correction':int((~cb&cc).sum()),'candidate_harm':int((cb&~cc).sum()),'net_correction':int((~cb&cc).sum()-(cb&~cc).sum()),'double_fault':int((~cb&~cc).sum()),'oracle_accuracy':float((cb|cc).mean())}
 for label,mask in [('positive',y==1),('negative',y==0),('grade2',a.dr_grade.to_numpy()==2)]:
  out[label]={'n':int(mask.sum()),'correction':int((~cb&cc&mask).sum()),'harm':int((cb&~cc&mask).sum()),'net':int((~cb&cc&mask).sum()-(cb&~cc&mask).sum()),'double_fault':int((~cb&~cc&mask).sum())}
 pt=a.groupby('patient_join').agg(y=('y_true','max'),positive_eyes=('y_true','sum'),base=(f'pred_{base}','max'),cand=(f'pred_{cand}','max'))
 yy=pt.y.to_numpy(int); bp=pt.base.to_numpy(int); cp=pt.cand.to_numpy(int); bc=bp==yy; ccp=cp==yy
 out['patient']={'correction':int((~bc&ccp).sum()),'harm':int((bc&~ccp).sum()),'net':int((~bc&ccp).sum()-(bc&~ccp).sum()),'double_fault':int((~bc&~ccp).sum())}
 u=pt.positive_eyes.to_numpy()==1
 out['unilateral_positive']={'n':int(u.sum()),'base_recall':float(bp[u].mean()),'candidate_recall':float(cp[u].mean()),'correction':int(((bp==0)&(cp==1)&u).sum()),'harm':int(((bp==1)&(cp==0)&u).sum()),'net':int(((bp==0)&(cp==1)&u).sum()-((bp==1)&(cp==0)&u).sum()),'double_fn':int(((bp==0)&(cp==0)&u).sum())}
 return out

def main():
 report={'protocol':'MAMBAOUT_MODERN_COMPLEMENTARITY_V2','decision':'FAIL','validation_only':True,'internal_access':False,'external_access':False,'threshold_search':False,'weight_search':False,'subset_search':False,'fix':'supports eye or eye_norm and normalizes patient_id'}
 try:
  for p in [MAMBA,MAXVIT]:
   if not p.exists(): raise FileNotFoundError(p)
  m=prep(pd.read_csv(MAMBA),'mamba','probability','prediction')
  x=prep(pd.read_csv(MAXVIT),'maxvit','probability_mean','prediction_mean')
  a=m.merge(x,on=['key','patient_join','eye_join','dr_grade','y_true'],how='inner',validate='one_to_one')
  if len(a)!=7026: raise RuntimeError(f'Mamba-MaxViT alignment={len(a)}, expected=7026')
  comp={'maxvit_vs_mambaout':pair(a,'maxvit','mamba')}
  if SWIN.exists():
   s=prep(pd.read_csv(SWIN),'swin','probability','prediction')
   b=m.merge(s,on=['key','patient_join','eye_join','dr_grade','y_true'],how='inner',validate='one_to_one')
   if len(b)==7026: comp['swin_vs_mambaout']=pair(b,'swin','mamba')
  c=comp['maxvit_vs_mambaout']
  passed=(c['grade2']['net']>=20 and c['unilateral_positive']['net']>=5 and c['net_correction']>=0)
  report.update(alignment_n=len(a),comparisons=comp,gate={'criteria':'Grade2 net >=20; unilateral patient net >=5; total net >=0','passed':passed},decision='RETAIN_FOR_EXCEPTIONAL_COMPLEMENTARITY_REVIEW' if passed else 'FINALIZE_AS_FIFTH_COMPARATOR_EXCLUDE_FROM_NEW3')
  a.to_csv(OUT/'aligned_mambaout_maxvit_validation_predictions.csv',index=False)
 except Exception as e:
  report['fatal_error']=repr(e); report['traceback']=traceback.format_exc()
 finally:
  (OUT/'MAMBAOUT_MODERN_COMPLEMENTARITY_ANALYSIS_V2.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
  print(json.dumps(report,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__': main()
