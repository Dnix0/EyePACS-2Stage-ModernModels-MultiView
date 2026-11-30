from pathlib import Path
import json, hashlib, traceback
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
RUN_DIR=ROOT/'outputs_maxvit_base384_direct_s42_b8w4_v1'
OUT=ROOT/'analysis_maxvit_base384_direct_s42_suitability_v1'; OUT.mkdir(exist_ok=True)
PRED=RUN_DIR/'best_f1_validation_predictions.csv'; RUN=RUN_DIR/'RUN_COMPLETE.json'; HIST=RUN_DIR/'history.json'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def norm_eye(x):
 s=str(x).strip().lower(); return {'l':'left','os':'left','left':'left','r':'right','od':'right','right':'right'}.get(s,s)
def met(y,p,t):
 q=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
 return {'n':len(y),'threshold':float(t),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def ece(y,p,b=15):
 rows=[];v=0.;edges=np.linspace(0,1,b+1)
 for i in range(b):
  m=(p>=edges[i])&(p<(edges[i+1]) if i<b-1 else p<=edges[i+1]);n=int(m.sum());c=float(p[m].mean()) if n else None;a=float(y[m].mean()) if n else None
  if n:v+=n/len(y)*abs(a-c)
  rows.append({'bin':i,'lower':edges[i],'upper':edges[i+1],'n':n,'mean_probability':c,'observed_positive_rate':a,'absolute_gap':abs(a-c) if n else None})
 return float(v),rows
def pairwise(a,path,name):
 if not path.exists():return {'model':name,'status':'NOT_FOUND','path':str(path)}
 b=pd.read_csv(path)
 for x in [a,b]:x['eye_norm']=x.eye.map(norm_eye);x['key']=x.patient_id.astype(str)+'|'+x.eye_norm
 cols=['key','y_true','probability','prediction']
 w=a[cols].merge(b[cols],on='key',suffixes=('_maxvit','_other'))
 if len(w)!=len(a) or not (w.y_true_maxvit==w.y_true_other).all():return {'model':name,'status':'ALIGNMENT_FAIL','aligned_n':len(w)}
 y=w.y_true_maxvit.to_numpy(int); cm=w.prediction_maxvit.to_numpy(int)==y;co=w.prediction_other.to_numpy(int)==y
 pos=y==1; neg=y==0
 return {'model':name,'status':'PASS','n':len(w),'probability_correlation':float(np.corrcoef(w.probability_maxvit,w.probability_other)[0,1]),'binary_disagreement':int((w.prediction_maxvit!=w.prediction_other).sum()),'maxvit_corrects_other':int((cm&~co).sum()),'maxvit_harms_other':int((~cm&co).sum()),'net_correction':int((cm&~co).sum()-(~cm&co).sum()),'double_fault':int((~cm&~co).sum()),'oracle_accuracy':float((cm|co).mean()),'positive_maxvit_correction':int((cm&~co&pos).sum()),'positive_maxvit_harm':int((~cm&co&pos).sum()),'negative_maxvit_correction':int((cm&~co&neg).sum()),'negative_maxvit_harm':int((~cm&co&neg).sum())}
def main():
 rep={'protocol':'MAXVIT_BASE384_DIRECT_S42_SUITABILITY_AUDIT_V1','decision':'FAIL','data_access':{'validation':True,'internal':False,'external':False}}
 try:
  for x in [PRED,RUN,HIST]:
   if not x.exists():raise FileNotFoundError(x)
  rc=json.load(open(RUN,encoding='utf-8'));d=pd.read_csv(PRED)
  req=['patient_id','eye','dr_grade','y_true','probability','prediction'];miss=[x for x in req if x not in d]
  if miss:raise RuntimeError('Missing columns '+str(miss))
  y=d.y_true.to_numpy(int);p=d.probability.to_numpy(float);t=float(rc['best']['threshold']);saved=d.prediction.to_numpy(int);calc=(p>=t).astype(int)
  overall=met(y,p,t);overall['ece15'],bins=ece(y,p,15)
  grades=[]
  for g,s in d.groupby('dr_grade'):
   gg=int(g);pr=s.probability.to_numpy(float);qq=(pr>=t).astype(int)
   grades.append({'grade':gg,'n':len(s),'mean_probability':float(np.mean(pr)),'median_probability':float(np.median(pr)),'p10':float(np.quantile(pr,.1)),'p25':float(np.quantile(pr,.25)),'p75':float(np.quantile(pr,.75)),'p90':float(np.quantile(pr,.9)),'positive_rate_or_recall':float(np.mean(qq)),'fn':int(np.sum(qq==0)) if gg>=2 else None,'fp':int(np.sum(qq==1)) if gg<2 else None})
  gdf=pd.DataFrame(grades);gdf.to_csv(OUT/'grade_summary.csv',index=False)
  fn=d[(d.y_true==1)&(calc==0)];grade2_fn=int((fn.dr_grade==2).sum())
  pt=d.groupby('patient_id').agg(y_true=('y_true','max'),probability=('probability','max'));patient=met(pt.y_true.to_numpy(int),pt.probability.to_numpy(float),t)
  eyes=d.groupby('patient_id').agg(positive_eyes=('y_true','sum'),probability=('probability','max'))
  groups={}
  for k,nm in [(1,'unilateral_positive'),(2,'bilateral_positive')]:
   s=eyes[eyes.positive_eyes==k];q=s.probability.to_numpy()>=t;groups[nm]={'n':len(s),'recall':float(q.mean()) if len(s) else None,'fn':int((~q).sum())}
  vals=np.unique(p);rows=[]
  for x in vals:
   m=met(y,p,float(x));rows.append({k:m[k] for k in ['threshold','f1','recall','specificity','precision','accuracy']})
  curve=pd.DataFrame(rows).sort_values('threshold');curve.to_csv(OUT/'threshold_curve.csv',index=False);best=float(curve.f1.max());plats={}
  for delta in [.001,.005,.01]:
   s=curve[curve.f1>=best-delta];plats[str(delta)]={'n_thresholds':len(s),'threshold_min':float(s.threshold.min()),'threshold_max':float(s.threshold.max()),'recall_min':float(s.recall.min()),'recall_max':float(s.recall.max()),'specificity_min':float(s.specificity.min()),'specificity_max':float(s.specificity.max())}
  pd.DataFrame(bins).to_csv(OUT/'reliability_bins.csv',index=False)
  candidates=[
   ('SwinV2',ROOT/'outputs_swinv2_base_direct_s42_b16w2_v1'/'best_f1_validation_predictions.csv'),
   ('DenseNet121',ROOT/'D121_DIRECT_S42_BESTF1_VALIDATION.csv'),
   ('ConvNeXt Joint Ordinal',ROOT/'CONVNEXT_JOINT_S42_B8W2_BESTF1_VALIDATION.csv.csv')]
  pairs=[pairwise(d.copy(),path,name) for name,path in candidates]
  # Performance gate first; safety and complementarity reviewed before Internal.
  if overall['f1']>=.80 and overall['auroc']>=.93 and overall['recall']>=.74:
   decision='PASS_TO_LOCKED_INTERNAL_REVIEW'
  elif overall['f1']>=.78 and overall['auroc']>=.92:
   decision='CONDITIONAL_PASS_TO_LOCKED_INTERNAL_REVIEW'
  else:decision='FAIL_AS_EXPANSION_CANDIDATE_KEEP_HYBRID_COMPARATOR'
  rep.update(decision=decision,lineage={'run_sha256':sha(RUN),'prediction_sha256':sha(PRED),'history_sha256':sha(HIST),'prediction_mismatch_after_threshold_reload':int(np.sum(saved!=calc))},official_best=rc['best'],image_level_recomputed=overall,grade_summary=grades,fn_composition={'total_fn':int(len(fn)),'grade2_fn':grade2_fn,'grade2_fraction_of_fn':grade2_fn/len(fn) if len(fn) else None},patient_max=patient,patient_subgroups=groups,threshold_plateaus=plats,pairwise_complementarity=pairs,policy={'locked_internal_recommended':decision!='FAIL_AS_EXPANSION_CANDIDATE_KEEP_HYBRID_COMPARATOR','three_seed_recommended':False,'stage1_stage2_recommended':False,'additional_tuning_recommended':False,'note':'Locked Internal requires human review of Grade 2, unilateral-positive, calibration, and pairwise results.'})
 except Exception as e:
  rep['fatal_error']=repr(e);rep['traceback']=traceback.format_exc()
 finally:
  (OUT/'MAXVIT_BASE384_DIRECT_S42_SUITABILITY_AUDIT.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(rep,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':main()
