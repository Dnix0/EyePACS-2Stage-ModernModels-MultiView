from pathlib import Path
import json, hashlib, traceback
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
RUN_DIR=ROOT/'outputs_swinv2_base_direct_s42_b16w2_v1'
PRED=RUN_DIR/'best_f1_validation_predictions.csv'
RUN=RUN_DIR/'RUN_COMPLETE.json'
HIST=RUN_DIR/'history.json'
OUT=ROOT/'analysis_swinv2_base_direct_s42_suitability_v1'; OUT.mkdir(exist_ok=True)

def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def ece(y,p,bins=15):
 edges=np.linspace(0,1,bins+1); total=len(y); score=0.; rows=[]
 for i in range(bins):
  mask=(p>=edges[i]) & (p<(edges[i+1]) if i<bins-1 else p<=edges[i+1])
  n=int(mask.sum())
  if n:
   conf=float(p[mask].mean()); acc=float(y[mask].mean()); score+=n/total*abs(acc-conf)
   rows.append({'bin':i,'lower':float(edges[i]),'upper':float(edges[i+1]),'n':n,'mean_probability':conf,'positive_rate':acc,'gap':acc-conf})
 return float(score),rows

def binary_metrics(y,p,t):
 pred=(p>=t).astype(int); tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 return {'n':len(y),'threshold':float(t),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'specificity':tn/(tn+fp) if tn+fp else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}

def threshold_curve(y,p):
 rows=[]
 for t in np.unique(p):
  m=binary_metrics(y,p,t); rows.append({k:m[k] for k in ['threshold','f1','precision','recall','specificity','tn','fp','fn','tp']})
 return pd.DataFrame(rows)

def main():
 report={'protocol':'SWINV2_BASE_DIRECT_S42_SUITABILITY_AUDIT_V1','decision':'FAIL','blockers':[],'warnings':[],'protected_internal_access':False,'protected_external_access':False}
 try:
  for f in [PRED,RUN,HIST]:
   if not f.exists():raise FileNotFoundError(f)
  d=pd.read_csv(PRED); run=json.load(open(RUN,encoding='utf-8')); hist=json.load(open(HIST,encoding='utf-8'))
  required=['manifest_row','patient_id','eye','dr_grade','image_name','image_path','y_true','probability','prediction']
  missing=[c for c in required if c not in d]
  if missing:raise RuntimeError(f'missing columns {missing}')
  t=float(run['best']['threshold']); y=d.y_true.to_numpy(int); p=d.probability.to_numpy(float); saved=d.prediction.to_numpy(int); calc=(p>=t).astype(int)
  report['lineage']={'prediction_sha256':sha256(PRED),'run_complete_sha256':sha256(RUN),'history_sha256':sha256(HIST),'n':len(d),'missing_by_column':{c:int(d[c].isna().sum()) for c in required},'duplicate_manifest_row':int(d.manifest_row.duplicated().sum()),'duplicate_image_path':int(d.image_path.duplicated().sum()),'prediction_mismatch':int((saved!=calc).sum()),'best_epoch':int(run['best']['epoch']),'last_epoch':int(run['last_epoch'])}
  report['image_level']=binary_metrics(y,p,t)
  E,rel=ece(y,p,15); report['calibration']={'ece15':E,'reliability_bins':rel}
  # classwise one-vs-rest calibration error
  e0,_=ece(1-y,1-p,15); e1,_=ece(y,p,15); report['calibration']['classwise_ece']={'negative':e0,'positive':e1}
  grades=[]
  for g,s in d.groupby('dr_grade'):
   predg=s.prediction.to_numpy(int); grades.append({'grade':int(g),'n':len(s),'predicted_positive':int(predg.sum()),'positive_rate_or_recall':float(predg.mean()),'false_negative':int(len(s)-predg.sum()) if int(g)>=2 else None,'prob_mean':float(s.probability.mean()),'prob_median':float(s.probability.median()),'prob_q10':float(s.probability.quantile(.1)),'prob_q90':float(s.probability.quantile(.9))})
  report['grade_summary']=grades
  # patient max
  pt=d.groupby('patient_id').agg(y_true=('y_true','max'),probability=('probability','max'))
  report['patient_max']=binary_metrics(pt.y_true.to_numpy(int),pt.probability.to_numpy(float),t)
  typ=d.groupby('patient_id').agg(positive_eyes=('y_true','sum'),probability=('probability','max'))
  report['patient_subgroups']={}
  for k,name in [(1,'unilateral_positive'),(2,'bilateral_positive')]:
   s=typ[typ.positive_eyes==k]; detected=s.probability.to_numpy()>=t
   report['patient_subgroups'][name]={'n':len(s),'recall':float(detected.mean()),'fn':int((~detected).sum())}
  # plateau
  curve=threshold_curve(y,p); best=float(curve.f1.max()); plateau={}
  for delta in [0.001,0.005,0.01]:
   q=curve[curve.f1>=best-delta]; plateau[str(delta)]={'n_thresholds':len(q),'threshold_min':float(q.threshold.min()),'threshold_max':float(q.threshold.max()),'recall_min':float(q.recall.min()),'recall_max':float(q.recall.max()),'specificity_min':float(q.specificity.min()),'specificity_max':float(q.specificity.max())}
  report['threshold_plateau']=plateau
  curve.to_csv(OUT/'threshold_curve.csv',index=False)
  pd.DataFrame(rel).to_csv(OUT/'reliability_bins.csv',index=False)
  # trajectory
  h=pd.DataFrame(hist); report['trajectory']={'epochs':len(h),'best_f1_epoch':int(h.loc[h.val_f1.idxmax(),'epoch']),'best_auc_epoch':int(h.loc[h.val_auroc.idxmax(),'epoch']),'last_5_f1_min':float(h.tail(5).val_f1.min()),'last_5_f1_max':float(h.tail(5).val_f1.max()),'last_5_auc_min':float(h.tail(5).val_auroc.min()),'last_5_auc_max':float(h.tail(5).val_auroc.max())}
  # Locked contextual references from current project records, not paired statistics.
  report['contextual_reference']={'convnext_joint_ordinal_3seed_validation':{'f1':0.8047,'auroc':0.9368,'recall':0.7529,'specificity':0.9716},'retfound_v1_validation':{'f1':0.57544957,'auroc':0.8279707,'recall':0.54117647,'specificity':0.918461}}
  g2=next(x for x in grades if x['grade']==2)
  # Decision: retain conditionally if close to strong reference and has acceptable clinical metrics, pending complementarity.
  img=report['image_level']; pat=report['patient_max']; uni=report['patient_subgroups']['unilateral_positive']
  pass_like=img['f1']>=0.79 and img['auroc']>=0.93 and g2['positive_rate_or_recall']>=0.70
  conditional=img['f1']>=0.76 and img['auroc']>=0.91 and img['recall']>=0.70
  if pass_like: report['decision']='PASS_TO_HIERARCHY_AND_3SEED_REVIEW'
  elif conditional: report['decision']='CONDITIONAL_PASS_RETAIN_FOR_COMPLEMENTARITY_AND_HIERARCHY_REVIEW'
  else: report['decision']='FAIL_AS_EXPANSION_CANDIDATE_KEEP_SINGLE_MODEL_COMPARATOR'
  report['next_actions']=['Do not access Internal or External','Compare aligned Validation predictions with supervised candidates','Complete threshold and calibration interpretation','Decide Stage1/Stage2 only after complementarity and Grade2/patient safety review','Do not start seeds 1234/2025 until final gate']
 except Exception as e:
  report['fatal_error']=repr(e); report['traceback']=traceback.format_exc()
 finally:
  (OUT/'SWINV2_BASE_DIRECT_S42_SUITABILITY_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(report,indent=2,ensure_ascii=False)); print('OUTPUT=',OUT)
if __name__=='__main__':main()
