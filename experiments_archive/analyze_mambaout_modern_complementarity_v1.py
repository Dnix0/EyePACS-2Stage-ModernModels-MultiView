from pathlib import Path
import json, traceback, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_mambaout_modern_complementarity_v1';OUT.mkdir(exist_ok=True)
MAMBA=ROOT/'outputs_mambaout_baseplus384_direct_s42_b20w4_v1'/'best_f1_validation_predictions.csv'
MAXVIT=ROOT/'analysis_maxvit_base384_3seed_meanprob_validation_v1'/'MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION.csv'
SWIN=ROOT/'outputs_swinv2_base_direct_s42_b16w2_v1'/'best_f1_validation_predictions.csv'
MAMBA_MET=ROOT/'outputs_mambaout_baseplus384_direct_s42_b20w4_v1'/'best_f1_metrics.json'
MAXVIT_JSON=ROOT/'analysis_maxvit_base384_3seed_meanprob_validation_v1'/'MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION_ANALYSIS.json'
SWIN_RUN=ROOT/'outputs_swinv2_base_direct_s42_b16w2_v1'/'RUN_COMPLETE.json'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def neye(x):
 s=str(x).strip().lower();return {'l':'left','os':'left','left':'left','r':'right','od':'right','right':'right'}.get(s,s)
def prep(d,model,prob_col='probability',pred_col='prediction'):
 d=d.copy();d['eye_norm']=d.eye.map(neye);d['key']=d.patient_id.astype(str)+'|'+d.eye_norm
 if d.key.duplicated().any():raise RuntimeError(f'{model}: duplicate patient-eye key')
 keep=['key','patient_id','eye_norm','dr_grade','y_true',prob_col,pred_col]
 d=d[keep].rename(columns={prob_col:f'prob_{model}',pred_col:f'pred_{model}'})
 return d
def met(y,p,q):
 tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
 return {'n':len(y),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def pair(a,base,cand):
 y=a.y_true.to_numpy(int); pb=a[f'prob_{base}'].to_numpy(float);pc=a[f'prob_{cand}'].to_numpy(float);qb=a[f'pred_{base}'].to_numpy(int);qc=a[f'pred_{cand}'].to_numpy(int)
 cb=qb==y;cc=qc==y
 out={'probability_correlation':float(np.corrcoef(pb,pc)[0,1]),'binary_disagreement':int((qb!=qc).sum()),'binary_disagreement_rate':float((qb!=qc).mean()),'candidate_correction':int((~cb&cc).sum()),'candidate_harm':int((cb&~cc).sum()),'net_correction':int((~cb&cc).sum()-(cb&~cc).sum()),'double_fault':int((~cb&~cc).sum()),'oracle_accuracy':float((cb|cc).mean())}
 for name,mask in [('positive',y==1),('negative',y==0),('grade2',a.dr_grade.to_numpy()==2)]:
  out[name]={'n':int(mask.sum()),'correction':int((~cb&cc&mask).sum()),'harm':int((cb&~cc&mask).sum()),'double_fault':int((~cb&~cc&mask).sum())}
 # patient and unilateral correction based on max probability and each locked threshold predictions already reflected only at image level;
 # patient decisions are recomputed by max of binary eye predictions for correction audit.
 pt=a.assign(correct_base=cb,correct_cand=cc).groupby('patient_id').agg(y=('y_true','max'),base=('pred_'+base,'max'),cand=('pred_'+cand,'max'),positive_eyes=('y_true','sum'))
 bp=pt.base.to_numpy(int);cp=pt.cand.to_numpy(int);yy=pt.y.to_numpy(int);bc=bp==yy;ccp=cp==yy
 out['patient']={'correction':int((~bc&ccp).sum()),'harm':int((bc&~ccp).sum()),'net_correction':int((~bc&ccp).sum()-(bc&~ccp).sum()),'double_fault':int((~bc&~ccp).sum())}
 uni=pt.positive_eyes.to_numpy()==1
 out['unilateral_positive']={'n':int(uni.sum()),'base_recall':float(bp[uni].mean()),'candidate_recall':float(cp[uni].mean()),'correction':int(((bp==0)&(cp==1)&uni).sum()),'harm':int(((bp==1)&(cp==0)&uni).sum()),'double_fn':int(((bp==0)&(cp==0)&uni).sum())}
 return out

def main():
 rep={'protocol':'MAMBAOUT_MODERN_COMPLEMENTARITY_V1','decision':'FAIL','validation_only':True,'internal_access':False,'external_access':False,'threshold_search':False,'weight_search':False,'subset_search':False}
 try:
  for p in [MAMBA,MAXVIT,MAMBA_MET,MAXVIT_JSON]:
   if not p.exists():raise FileNotFoundError(p)
  m=prep(pd.read_csv(MAMBA),'mamba')
  xraw=pd.read_csv(MAXVIT);x=prep(xraw,'maxvit','probability_mean','prediction_mean')
  a=m.merge(x,on=['key','patient_id','eye_norm','dr_grade','y_true'],how='inner',validate='one_to_one')
  if len(a)!=7026:raise RuntimeError(f'Mamba-MaxViT alignment {len(a)}/7026')
  comparisons={'maxvit_vs_mambaout':pair(a,'maxvit','mamba')}
  models={'mambaout':met(a.y_true.to_numpy(int),a.prob_mamba.to_numpy(float),a.pred_mamba.to_numpy(int)),'maxvit_3seed_mean':met(a.y_true.to_numpy(int),a.prob_maxvit.to_numpy(float),a.pred_maxvit.to_numpy(int))}
  if SWIN.exists() and SWIN_RUN.exists():
   s=prep(pd.read_csv(SWIN),'swin');b=m.merge(s,on=['key','patient_id','eye_norm','dr_grade','y_true'],how='inner',validate='one_to_one')
   if len(b)==7026:
    comparisons['swin_vs_mambaout']=pair(b,'swin','mamba');models['swin']=met(b.y_true.to_numpy(int),b.prob_swin.to_numpy(float),b.pred_swin.to_numpy(int))
  # Gate: retain only for exceptional complementarity if positive/grade2/unilateral net correction is meaningfully positive.
  c=comparisons['maxvit_vs_mambaout']; exceptional=(c['grade2']['correction']-c['grade2']['harm']>=20 and c['unilateral_positive']['correction']-c['unilateral_positive']['harm']>=5 and c['net_correction']>=0)
  rep.update(input_sha256={'mambaout':sha(MAMBA),'maxvit':sha(MAXVIT)},alignment_n=len(a),model_metrics=models,comparisons=comparisons,gate={'exceptional_complementarity_required':True,'criteria':'grade2 net correction >=20, unilateral patient net correction >=5, total net correction >=0','passed':exceptional},decision='RETAIN_FOR_EXCEPTIONAL_COMPLEMENTARITY_REVIEW' if exceptional else 'FINALIZE_AS_FIFTH_COMPARATOR_EXCLUDE_FROM_NEW3')
  a.to_csv(OUT/'aligned_mambaout_maxvit_validation_predictions.csv',index=False)
 except Exception as e:
  rep['fatal_error']=repr(e);rep['traceback']=traceback.format_exc()
 finally:
  (OUT/'MAMBAOUT_MODERN_COMPLEMENTARITY_ANALYSIS.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(rep,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':main()
