from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
RUN_DIR=ROOT/'outputs_deit3_base_direct_s42_b24w4_v1'
OUT=ROOT/'analysis_deit3_base_direct_s42_suitability_v1';OUT.mkdir(exist_ok=True)
PRED=RUN_DIR/'best_f1_validation_predictions.csv'; RUN=RUN_DIR/'RUN_COMPLETE.json'; HIST=RUN_DIR/'history.json'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def met(y,p,t):
 q=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
 return {'n':len(y),'threshold':t,'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def ece(y,p,b=15):
 edges=np.linspace(0,1,b+1);z=0.;rows=[]
 for i in range(b):
  m=(p>=edges[i])&(p<(edges[i+1]) if i<b-1 else p<=edges[i+1])
  n=int(m.sum());conf=float(p[m].mean()) if n else None;acc=float(y[m].mean()) if n else None
  if n:z+=n/len(y)*abs(acc-conf)
  rows.append({'bin':i,'lower':edges[i],'upper':edges[i+1],'n':n,'mean_probability':conf,'observed_positive_rate':acc})
 return float(z),rows
def norm_eye(x):
 s=str(x).strip().lower();return {'l':'left','os':'left','left':'left','r':'right','od':'right','right':'right'}.get(s,s)
def main():
 for p in [PRED,RUN,HIST]:
  if not p.exists():raise FileNotFoundError(p)
 rc=json.load(open(RUN,encoding='utf-8'));d=pd.read_csv(PRED)
 req=['patient_id','eye','dr_grade','y_true','probability','prediction']
 miss=[c for c in req if c not in d]
 if miss:raise RuntimeError('missing columns '+str(miss))
 y=d.y_true.to_numpy(int);p=d.probability.to_numpy(float);t=float(rc['best']['threshold']);q=d.prediction.to_numpy(int)
 recompute=(p>=t).astype(int);mismatch=int((q!=recompute).sum())
 overall=met(y,p,t);overall['ece15'],bins=ece(y,p,15)
 grades=[]
 for g,s in d.groupby('dr_grade'):
  gg=int(g);pred=s.prediction.to_numpy(int)
  grades.append({'grade':gg,'n':len(s),'mean_probability':float(s.probability.mean()),'median_probability':float(s.probability.median()),'p10':float(s.probability.quantile(.1)),'p90':float(s.probability.quantile(.9)),'positive_rate_or_recall':float(pred.mean()),'fn':int((pred==0).sum()) if gg>=2 else None})
 pt=d.groupby('patient_id').agg(y_true=('y_true','max'),probability=('probability','max'));patient=met(pt.y_true.to_numpy(int),pt.probability.to_numpy(float),t)
 z=d.copy();z['eye_norm']=z.eye.map(norm_eye);sub=z.groupby('patient_id').agg(positive_eyes=('y_true','sum'),probability=('probability','max'))
 subgroups={}
 for k,nm in [(1,'unilateral_positive'),(2,'bilateral_positive')]:
  s=sub[sub.positive_eyes==k];pred=(s.probability.to_numpy()>=t);subgroups[nm]={'n':len(s),'recall':float(pred.mean()) if len(s) else None,'fn':int((~pred).sum())}
 # exact threshold curve and plateaus
 vals=np.unique(p);rows=[]
 for x in vals:
  mm=met(y,p,float(x));rows.append({'threshold':x,'f1':mm['f1'],'recall':mm['recall'],'specificity':mm['specificity'],'precision':mm['precision']})
 curve=pd.DataFrame(rows).sort_values('threshold');curve.to_csv(OUT/'threshold_curve.csv',index=False)
 best=float(curve.f1.max());plateaus={}
 for delta in [.001,.005,.01]:
  s=curve[curve.f1>=best-delta];plateaus[str(delta)]={'threshold_min':float(s.threshold.min()),'threshold_max':float(s.threshold.max()),'recall_min':float(s.recall.min()),'recall_max':float(s.recall.max()),'specificity_min':float(s.specificity.min()),'specificity_max':float(s.specificity.max())}
 pd.DataFrame(bins).to_csv(OUT/'reliability_bins.csv',index=False)
 # Optional same-split SwinV2 comparison, no ensemble/threshold search
 sw=ROOT/'outputs_swinv2_base_direct_s42_b16w2_v1'/'best_f1_validation_predictions.csv'
 pair=None
 if sw.exists():
  s=pd.read_csv(sw);a=d.copy();a['key']=a.patient_id.astype(str)+'|'+a.eye.map(norm_eye);s['key']=s.patient_id.astype(str)+'|'+s.eye.map(norm_eye)
  w=a.merge(s[['key','y_true','probability','prediction']],on='key',suffixes=('_deit','_swin'))
  if len(w)==len(a) and (w.y_true_deit==w.y_true_swin).all():
   cd=(w.prediction_deit==w.y_true_deit);cs=(w.prediction_swin==w.y_true_deit)
   pair={'n':len(w),'probability_correlation':float(np.corrcoef(w.probability_deit,w.probability_swin)[0,1]),'binary_disagreement':int((w.prediction_deit!=w.prediction_swin).sum()),'deit_corrects_swin':int((cd&~cs).sum()),'deit_harms_swin':int((~cd&cs).sum()),'net_correction':int((cd&~cs).sum()-(~cd&cs).sum()),'double_fault':int((~cd&~cs).sum()),'oracle_accuracy':float((cd|cs).mean())}
 # conservative gate
 if overall['f1']>=.76 and overall['auroc']>=.91:
  decision='CONDITIONAL_PASS_REVIEW_FOR_INTERNAL'
 elif pair and pair['net_correction']>=25 and pair['oracle_accuracy']>=.94:
  decision='COMPARATOR_WITH_EXCEPTIONAL_COMPLEMENTARITY_REVIEW'
 else:
  decision='FAIL_AS_EXPANSION_CANDIDATE_KEEP_GLOBAL_TRANSFORMER_COMPARATOR'
 report={'protocol':'DEIT3_BASE_DIRECT_S42_SUITABILITY_AUDIT_V1','decision':decision,'internal_access':False,'external_access':False,'lineage':{'run_sha256':sha(RUN),'prediction_sha256':sha(PRED),'history_sha256':sha(HIST),'prediction_mismatch_after_reload':mismatch},'official_best':rc['best'],'image_level_recomputed':overall,'grade_summary':grades,'patient_max':patient,'patient_subgroups':subgroups,'threshold_plateaus':plateaus,'optional_swinv2_pairwise':pair,'final_policy':{'locked_internal_recommended':decision!='FAIL_AS_EXPANSION_CANDIDATE_KEEP_GLOBAL_TRANSFORMER_COMPARATOR','three_seed_recommended':False,'stage1_stage2_recommended':False,'additional_tuning_recommended':False}}
 (OUT/'DEIT3_BASE_DIRECT_S42_SUITABILITY_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(report,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':main()
