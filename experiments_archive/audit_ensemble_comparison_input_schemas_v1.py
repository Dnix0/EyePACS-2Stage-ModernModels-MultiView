from pathlib import Path
import json, hashlib, traceback
import numpy as np, pandas as pd

M=Path(r'C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView')
L=Path(r'C:\Users\User\code\Diabetic_Retinopathy_Ensemble_PatientDefB')
OUT=M/'analysis_ensemble_comparison_input_schemas_v1';OUT.mkdir(parents=True,exist_ok=True)
FILES={
'MAXVIT_INTERNAL':M/'evaluation_maxvit_base384_3seed_meanprob_locked_internal_v1/MAXVIT_BASE384_3SEED_MEANPROB_INTERNAL_LOCKED.csv',
'CONVNEXT_INTERNAL':M/'analysis_convnext_joint_b8w2_3seed_internal_locked_v1/CONVNEXT_JOINT_B8W2_3SEED_MEAN_INTERNAL_LOCKED.csv',
'SWINV2_INTERNAL':M/'evaluation_swinv2_base_s42_locked_internal_v1/swinv2_base_s42_locked_internal_predictions.csv',
'DENSENET121_INTERNAL':L/'analysis/locked_original3_internal_test_once/densenet121_best_f1_3seed_mean_internal_test.npz',
'EFFICIENTNETB3_INTERNAL':L/'analysis/efficientnet_b3_3seed_mean/efficientnet_b3_best_f1_3seed_mean_internal_test.npz',
'RESNET50_INTERNAL':L/'analysis/resnet50_3seed_mean/resnet50_best_f1_3seed_mean_internal_test.npz',
'ORIGINAL3_INTERNAL':L/'analysis/locked_original3_internal_test_once/locked_original3_best_f1_3seed_mean_internal_test.npz',
'ORIGINAL3_LOCK':L/'analysis/balanced_original3_final_lock/BALANCED_ORIGINAL3_FINAL_LOCK.json',
'MAXVIT_VALIDATION':M/'analysis_maxvit_base384_3seed_meanprob_validation_v1/MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION.csv',
'CONVNEXT_VALIDATION':M/'analysis_convnext_joint_b8w2_3seed_validation_v3/CONVNEXT_JOINT_B8W2_3SEED_MEAN_VALIDATION.csv',
'SWINV2_VALIDATION':M/'outputs_swinv2_base_direct_s42_b16w2_v1/best_f1_validation_predictions.csv',
'DENSENET121_VALIDATION':L/'analysis/densenet121_nofrequency_3seed_mean/densenet121_nofrequency_best_f1_3seed_mean_val.npz',
'EFFICIENTNETB3_VALIDATION':L/'analysis/efficientnet_b3_3seed_mean/efficientnet_b3_best_f1_3seed_mean_val.npz',
'RESNET50_VALIDATION':L/'analysis/resnet50_3seed_mean/resnet50_best_f1_3seed_mean_val.npz',
'ORIGINAL3_VALIDATION':L/'analysis/balanced_original3_final_lock/balanced_original3_locked_validation_reference.npz'}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def arrdesc(a):
 a=np.asarray(a);r={'shape':list(a.shape),'dtype':str(a.dtype)}
 if a.size and np.issubdtype(a.dtype,np.number):
  af=a.astype(float,copy=False);r.update(min=float(np.nanmin(af)),max=float(np.nanmax(af)),nan=int(np.isnan(af).sum()))
 return r

def main():
 r={'protocol':'ENSEMBLE_COMPARISON_INPUT_SCHEMAS_V1','decision':'FAIL','entries':{},'blockers':[]}
 try:
  for name,p in FILES.items():
   e={'path':str(p),'exists':p.exists()}
   if not p.exists():r['blockers'].append(name);r['entries'][name]=e;continue
   e.update(size_bytes=p.stat().st_size,sha256=sha(p),suffix=p.suffix.lower())
   if p.suffix.lower()=='.csv':
    d=pd.read_csv(p);e.update(rows=len(d),columns=d.columns.tolist(),dtypes={c:str(d[c].dtype) for c in d.columns},missing={c:int(d[c].isna().sum()) for c in d.columns})
   elif p.suffix.lower()=='.npz':
    with np.load(p,allow_pickle=True) as z:e['arrays']={k:arrdesc(z[k]) for k in z.files}
   elif p.suffix.lower()=='.json':
    x=json.loads(p.read_text(encoding='utf-8'));e['json_keys']=list(x) if isinstance(x,dict) else []
   r['entries'][name]=e
  r['decision']='PASS_TO_LOCKED_ENSEMBLE_COMPARISON_BUILD' if not r['blockers'] else 'REVIEW_MISSING_INPUTS'
 except Exception as ex:r['fatal_error']=repr(ex);r['traceback']=traceback.format_exc()
 out=OUT/'ENSEMBLE_COMPARISON_INPUT_SCHEMAS_V1.json';out.write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(r,indent=2,ensure_ascii=False));print('OUTPUT=',out)
if __name__=='__main__':main()
