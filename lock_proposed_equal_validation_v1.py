from pathlib import Path
import hashlib, json, shutil
import pandas as pd

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'analysis_new2_vs_proposed_equal_weighted_validation'
MET=SRC/'NEW2_VS_PROPOSED_EQUAL_WEIGHTED_VALIDATION_METRICS.csv'
PRED=SRC/'NEW2_VS_PROPOSED_EQUAL_WEIGHTED_ALIGNED_PREDICTIONS.csv'
SUM=SRC/'NEW2_VS_PROPOSED_EQUAL_WEIGHTED_VALIDATION_SUMMARY.json'
OUT=ROOT/'locked_proposed_equal_50_50_validation_v1'
OUT.mkdir(exist_ok=True)

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
for p in [MET,PRED,SUM]:
 if not p.exists(): raise FileNotFoundError(p)
m=pd.read_csv(MET)
sel=m[(m.model=='Proposed_SV_MV')&(m.rule=='equal_50_50')].copy()
if set(sel.path)!={'Hard','Soft'} or len(sel)!=2: raise RuntimeError('Expected exactly Proposed Equal Hard and Soft rows')
hard=sel[sel.path=='Hard'].iloc[0]; soft=sel[sel.path=='Soft'].iloc[0]
lock={
 'decision':'LOCKED_FOR_PROTECTED_EVALUATION',
 'scope':'Validation-selected configuration; not final generalization evidence',
 'configuration':{
  'name':'Proposed Equal 50:50',
  'model_1':'MaxViT Single-View Two-Stage 3-seed mean probability',
  'model_2':'SwinV2 Multi-View Two-Stage 3-seed mean probability',
  'maxvit_weight':0.5,'swinv2_mv_weight':0.5,
  'stage1_formula':'0.5*p1_maxvit_sv_mean3 + 0.5*p1_swinv2_mv_mean3',
  'stage2_formula':'0.5*p2_maxvit_sv_mean3 + 0.5*p2_swinv2_mv_mean3',
  'hard_formula':'I(p1_ensemble >= t1) AND I(p2_ensemble >= t2)',
  'soft_formula':'p1_ensemble * p2_ensemble',
  'primary_path':'Hard Cascade (safety-oriented)',
  'secondary_path':'Soft Product (continuous-score)'
 },
 'thresholds':{
  'stage1':float(hard.stage1_threshold),
  'stage2':float(hard.stage2_threshold),
  'soft_product':float(soft.threshold)
 },
 'validation_reference':{
  'hard':{k:(None if pd.isna(hard[k]) else float(hard[k])) for k in ['f1','recall','specificity','grade2_positive_rate','patient_recall','patient_fn','fp','fn']},
  'soft':{k:(None if pd.isna(soft[k]) else float(soft[k])) for k in ['f1','recall','specificity','auroc','grade2_positive_rate','patient_recall','patient_fn','fp','fn','brier','nll','ece15']}
 },
 'selection_rationale':'Validation improvement signal in Hard Cascade under both prespecified rules; equal 50:50 chosen for parsimony and no material consistent advantage from fixed 60:40.',
 'prohibited':[
  'No threshold retuning on Internal test, independent holdout, or external datasets',
  'No weight grid or post-hoc weight selection',
  'No switching between equal and 60:40 after protected/external results',
  'No checkpoint or combination-formula reselection using protected/external labels'
 ],
 'next_evaluation_order':['Internal test','Independent EyePACS holdout','MaxViT Messidor-2 Direct audit','IDRiD','Messidor-2','APTOS 2019'],
 'source_sha256':{'metrics':sha(MET),'aligned_predictions':sha(PRED),'summary':sha(SUM)}
}
(OUT/'PROPOSED_EQUAL_50_50_VALIDATION_LOCK.json').write_text(json.dumps(lock,ensure_ascii=False,indent=2),encoding='utf-8')
sel.to_csv(OUT/'PROPOSED_EQUAL_50_50_VALIDATION_REFERENCE_METRICS.csv',index=False)
# Preserve exact aligned input as immutable copy for reproducibility.
shutil.copy2(PRED,OUT/'PROPOSED_EQUAL_50_50_VALIDATION_ALIGNED_PREDICTIONS.csv')
print(json.dumps(lock,ensure_ascii=False,indent=2))
print('\n[LOCKED]',OUT.resolve())
