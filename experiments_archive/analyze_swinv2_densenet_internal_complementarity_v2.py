from pathlib import Path
import pandas as pd, numpy as np, json, hashlib, math, traceback
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parent
SWIN=ROOT/'evaluation_swinv2_base_s42_locked_internal_v1'/'swinv2_base_s42_locked_internal_predictions.csv'
DENSE_CAND=[
 ROOT/'exported_internal_npz_for_complementarity_v1'/'densenet121_best_f1_3seed_mean_internal_test.csv',
 Path(r'C:\Users\User\code\Diabetic_Retinopathy_Ensemble_PatientDefB\analysis\locked_original3_internal_test_once\densenet121_best_f1_3seed_mean_internal_test.csv')]
OUT=ROOT/'analysis_swinv2_densenet_internal_complementarity_v2'; OUT.mkdir(exist_ok=True)
SWIN_T=0.27747300267219543; DENSE_T=0.41

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def safe_logit(p):
 p=np.clip(np.asarray(p,float),1e-7,1-1e-7); return np.log(p/(1-p))
def centered(p,t): return 1/(1+np.exp(-(safe_logit(p)-safe_logit(t))))
def met(y,p,pred):
 y=np.asarray(y,int);pred=np.asarray(pred,int);p=np.asarray(p,float)
 tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'n':len(y),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def subgroup(df,predcol):
 out={}
 for g,s in df.groupby('dr_grade'):
  out[str(int(g))]={'n':len(s),'positive_rate_or_recall':float(s[predcol].mean()),'fn':int(((s.y_true==1)&(s[predcol]==0)).sum())}
 return out

def main():
 r={'protocol':'SWINV2_DENSENET_INTERNAL_COMPLEMENTARITY_V2','decision':'FAIL','internal_used_for_model_tuning':False,'weights_searched':False,'thresholds_searched':False}
 try:
  dense=next((p for p in DENSE_CAND if p.exists()),None)
  if not SWIN.exists(): raise FileNotFoundError(SWIN)
  if dense is None: raise FileNotFoundError('DenseNet exported CSV not found in expected locations')
  s=pd.read_csv(SWIN); d=pd.read_csv(dense)
  req=['patient_id','eye','dr_grade','image_name','y_true','probability']
  for name,x in [('SwinV2',s),('DenseNet',d)]:
   miss=[c for c in req if c not in x];
   if miss: raise KeyError(f'{name} missing {miss}')
  # Stable clinical key alignment. DenseNet image_name may be '21_left', while SwinV2 may store a PNG filename.
  def norm_pid(v):
   z=str(v).strip()
   try:
    f=float(z)
    if f.is_integer(): return str(int(f))
   except Exception: pass
   return z.lower()
  def norm_eye(v):
   z=str(v).strip().lower()
   return {'l':'left','os':'left','r':'right','od':'right'}.get(z,z)
  for x in [s,d]:
   x['_pid_key']=x.patient_id.map(norm_pid)
   x['_eye_key']=x.eye.map(norm_eye)
   x['_align_key']=x['_pid_key']+'|'+x['_eye_key']
  if s._align_key.duplicated().any() or d._align_key.duplicated().any():
   raise RuntimeError('patient_id+eye alignment key is not one-to-one')
  a=s.merge(d,on='_align_key',suffixes=('_swin','_dense'),validate='one_to_one')
  if len(a)!=3514 or len(a)!=len(s) or len(a)!=len(d): raise RuntimeError(f'alignment n={len(a)}, s={len(s)}, d={len(d)}')
  for c in ['patient_id','eye','dr_grade','y_true']:
   left=a[f'{c}_swin'].map(norm_pid if c=='patient_id' else (norm_eye if c=='eye' else lambda v:str(v).strip()))
   right=a[f'{c}_dense'].map(norm_pid if c=='patient_id' else (norm_eye if c=='eye' else lambda v:str(v).strip()))
   if not (left==right).all(): raise RuntimeError(f'{c} mismatch after patient_id+eye alignment')
  a=a.rename(columns={'patient_id_swin':'patient_id','eye_swin':'eye','dr_grade_swin':'dr_grade','y_true_swin':'y_true','probability_swin':'p_swin','probability_dense':'p_dense'})
  a['pred_swin']=a.get('prediction_swin',(a.p_swin>=SWIN_T).astype(int)).astype(int)
  a['pred_dense']=a.get('prediction_dense',(a.p_dense>=DENSE_T).astype(int)).astype(int)
  # Pre-specified equal ensemble: threshold-centered logit scores, equal average, fixed 0.5.
  a['score_swin_centered']=centered(a.p_swin,SWIN_T);a['score_dense_centered']=centered(a.p_dense,DENSE_T)
  a['p_equal_centered']=(a.score_swin_centered+a.score_dense_centered)/2
  a['pred_equal_centered']=(a.p_equal_centered>=.5).astype(int)
  y=a.y_true.astype(int).to_numpy()
  r['lineage']={'swin_csv':str(SWIN),'swin_sha256':sha(SWIN),'dense_csv':str(dense),'dense_sha256':sha(dense),'n_aligned':len(a),'alignment_key':'normalized patient_id + eye','metadata_mismatch':0}
  r['locked_controls']={'swin_threshold':SWIN_T,'dense_threshold':DENSE_T,'ensemble':'equal mean of threshold-centered logit probabilities','ensemble_threshold':0.5}
  r['metrics']={'swinv2':met(y,a.p_swin,a.pred_swin),'densenet':met(y,a.p_dense,a.pred_dense),'equal_centered_50_50':met(y,a.p_equal_centered,a.pred_equal_centered)}
  # paired complementarity, DenseNet as reference
  dense_ok=a.pred_dense.to_numpy()==y;swin_ok=a.pred_swin.to_numpy()==y
  corr=int((~dense_ok&swin_ok).sum());harm=int((dense_ok&~swin_ok).sum());bothwrong=int((~dense_ok&~swin_ok).sum())
  r['paired']={'probability_pearson':float(np.corrcoef(a.p_dense,a.p_swin)[0,1]),'prediction_disagreement':int((a.pred_dense!=a.pred_swin).sum()),'prediction_disagreement_rate':float((a.pred_dense!=a.pred_swin).mean()),'swin_corrects_dense_errors':corr,'swin_harms_dense_correct':harm,'net_correction':corr-harm,'double_fault':bothwrong,'oracle_accuracy':float((dense_ok|swin_ok).mean()),'mcnemar_exact_p':float(binomtest(min(corr,harm),corr+harm,.5).pvalue) if corr+harm else 1.0}
  r['grade_metrics']={k:{'swinv2':v,'densenet':subgroup(a,'pred_dense')[k],'ensemble':subgroup(a,'pred_equal_centered')[k]} for k,v in subgroup(a,'pred_swin').items()}
  # Grade2 correction / harm
  g2=a.dr_grade.astype(int)==2
  r['grade2_paired']={'swin_corrects_dense_fn':int((g2&(a.pred_dense==0)&(a.pred_swin==1)).sum()),'swin_harms_dense_tp':int((g2&(a.pred_dense==1)&(a.pred_swin==0)).sum()),'both_fn':int((g2&(a.pred_dense==0)&(a.pred_swin==0)).sum())}
  # patient max using each locked decision space; ensemble max centered score
  pt=a.groupby('patient_id').agg(y_true=('y_true','max'),p_swin=('p_swin','max'),p_dense=('p_dense','max'),p_ens=('p_equal_centered','max'),positive_eyes=('y_true','sum'))
  pt['pred_swin']=(pt.p_swin>=SWIN_T).astype(int);pt['pred_dense']=(pt.p_dense>=DENSE_T).astype(int);pt['pred_ens']=(pt.p_ens>=.5).astype(int)
  r['patient_metrics']={'swinv2':met(pt.y_true,pt.p_swin,pt.pred_swin),'densenet':met(pt.y_true,pt.p_dense,pt.pred_dense),'ensemble':met(pt.y_true,pt.p_ens,pt.pred_ens)}
  r['patient_subgroups']={}
  for k,n in [(1,'unilateral_positive'),(2,'bilateral_positive')]:
   q=pt[pt.positive_eyes==k];r['patient_subgroups'][n]={'n':len(q),'swin_recall':float(q.pred_swin.mean()),'dense_recall':float(q.pred_dense.mean()),'ensemble_recall':float(q.pred_ens.mean()),'swin_corrects_dense_fn':int(((q.pred_dense==0)&(q.pred_swin==1)).sum()),'swin_harms_dense_tp':int(((q.pred_dense==1)&(q.pred_swin==0)).sum())}
  a['image_name']=a['image_name_swin'];
  keep=['image_name','patient_id','eye','dr_grade','y_true','p_swin','pred_swin','p_dense','pred_dense','p_equal_centered','pred_equal_centered']
  a[keep].to_csv(OUT/'aligned_predictions_and_equal_ensemble.csv',index=False,float_format='%.17g')
  r['decision']='PASS_ANALYSIS_COMPLETE_REVIEW_BEFORE_NEW3_DECISION'
 except Exception as e:
  r['fatal_error']=repr(e);r['traceback']=traceback.format_exc()
 finally:
  (OUT/'SWINV2_DENSENET_INTERNAL_COMPLEMENTARITY_V2.json').write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8')
  print(json.dumps(r,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':main()
