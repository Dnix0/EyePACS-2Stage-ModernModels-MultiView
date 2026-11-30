from pathlib import Path
import pandas as pd, numpy as np, json, hashlib, traceback
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_maxvit_base384_3seed_meanprob_validation_v1'; OUT.mkdir(exist_ok=True)
FILES={42:ROOT/'outputs_maxvit_base384_direct_s42_b8w4_v1'/'best_f1_validation_predictions.csv',1234:ROOT/'outputs_maxvit_base384_direct_s1234_b8w4_v1'/'best_f1_validation_predictions.csv',2025:ROOT/'outputs_maxvit_base384_direct_s2025_b8w4_v1'/'best_f1_validation_predictions.csv'}
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def norm_eye(x):
 s=str(x).strip().lower();return {'l':'left','os':'left','left':'left','r':'right','od':'right','right':'right'}.get(s,s)
def metrics(y,p,t):
 q=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
 return {'n':len(y),'threshold':float(t),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def ece(y,p,b=15):
 e=0.;edges=np.linspace(0,1,b+1)
 for i in range(b):
  m=(p>=edges[i])&(p<(edges[i+1]) if i<b-1 else p<=edges[i+1])
  if m.any():e+=m.mean()*abs(y[m].mean()-p[m].mean())
 return float(e)
def exact_threshold(y,p):
 vals=np.unique(p);best=None
 for t in vals:
  m=metrics(y,p,t);key=(m['f1'],m['recall'],-t)
  if best is None or key>best[0]:best=(key,float(t),m)
 return best[1],best[2]
def main():
 rep={'protocol':'MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION_V1','decision':'FAIL','protected_internal_access':False,'protected_external_access':False}
 try:
  ds={}
  for seed,path in FILES.items():
   if not path.exists():raise FileNotFoundError(path)
   d=pd.read_csv(path);d['eye_norm']=d.eye.map(norm_eye);d['key']=d.patient_id.astype(str)+'|'+d.eye_norm
   if d.key.duplicated().any():raise RuntimeError(f'duplicate key seed {seed}')
   ds[seed]=d
  base=ds[42].copy(); cols=['key','y_true','dr_grade','patient_id','eye_norm']
  a=base[cols+['probability']].rename(columns={'probability':'probability_s42'})
  for s in [1234,2025]:
   b=ds[s][cols+['probability']].rename(columns={'probability':f'probability_s{s}'})
   a=a.merge(b,on=cols,how='inner',validate='one_to_one')
  if len(a)!=7026:raise RuntimeError(f'aligned n={len(a)} expected 7026')
  a['probability_mean']=a[['probability_s42','probability_s1234','probability_s2025']].mean(axis=1)
  y=a.y_true.to_numpy(int);p=a.probability_mean.to_numpy(float);t,m=exact_threshold(y,p);m['ece15']=ece(y,p)
  a['prediction_mean']=(p>=t).astype(int);a.to_csv(OUT/'MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION.csv',index=False)
  grades=[]
  for g,s in a.groupby('dr_grade'):
   q=s.prediction_mean.to_numpy(int);grades.append({'grade':int(g),'n':len(s),'positive_rate_or_recall':float(q.mean()),'fn':int(((s.y_true==1)&(q==0)).sum()),'fp':int(((s.y_true==0)&(q==1)).sum()),'mean_probability':float(s.probability_mean.mean())})
  pt=a.groupby('patient_id').agg(y_true=('y_true','max'),probability=('probability_mean','max')); patient=metrics(pt.y_true.to_numpy(int),pt.probability.to_numpy(float),t)
  eyes=a.groupby('patient_id').agg(positive_eyes=('y_true','sum'),probability=('probability_mean','max'));sub={}
  for k,nm in [(1,'unilateral_positive'),(2,'bilateral_positive')]:
   s=eyes[eyes.positive_eyes==k];q=s.probability.to_numpy()>=t;sub[nm]={'n':len(s),'recall':float(q.mean()),'fn':int((~q).sum())}
  corr=a[['probability_s42','probability_s1234','probability_s2025']].corr().to_dict()
  rep.update(decision='PASS_TO_PROTOCOL_LOCK_REVIEW',input_sha256={str(k):sha(v) for k,v in FILES.items()},alignment={'n':len(a),'unique_keys':int(a.key.nunique())},mean_probability_metrics=m,grade_metrics=grades,patient_max=patient,patient_subgroups=sub,seed_probability_correlation=corr,final_threshold=float(t),policy={'threshold_source':'three-seed mean Validation probability only','aggregation':'arithmetic mean','internal_accessed':False,'next':'review and lock before Internal'})
 except Exception as e:
  rep['fatal_error']=repr(e);rep['traceback']=traceback.format_exc()
 finally:
  (OUT/'MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION_ANALYSIS.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(rep,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':main()
