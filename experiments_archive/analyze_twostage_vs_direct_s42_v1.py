from pathlib import Path
import pandas as pd, numpy as np, json, hashlib, traceback
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_twostage_vs_direct_s42_v1';OUT.mkdir(exist_ok=True)
SPECS={
 'maxvit':{
  'two':ROOT/'analysis_twostage_oneclick_s42_validation_v1/MAXVIT_S42_TWOSTAGE_VALIDATION.csv',
  'direct_candidates':[ROOT/'outputs_maxvit_base384_direct_s42_b8w4_v1/best_f1_validation_predictions.csv'],
  'direct_prob':['probability','y_prob'],'direct_pred':['prediction','y_pred']},
 'swinv2':{
  'two':ROOT/'analysis_twostage_oneclick_s42_validation_v1/SWINV2_S42_TWOSTAGE_VALIDATION.csv',
  'direct_candidates':[ROOT/'outputs_swinv2_base_direct_s42_b16w2_v1/best_f1_validation_predictions.csv'],
  'direct_prob':['probability','y_prob'],'direct_pred':['prediction','y_pred']},
}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def norm_eye(x):
 s=str(x).strip().lower();return {'l':'left','os':'left','left':'left','r':'right','od':'right','right':'right'}.get(s,s)
def prep(d,prefix,prob,pred):
 d=d.copy();d['patient_id']=pd.to_numeric(d.patient_id,errors='raise').astype('int64');d['eye_norm']=d.eye.map(norm_eye);d['key']=d.patient_id.astype(str)+'|'+d.eye_norm
 if d.key.duplicated().any():raise RuntimeError(prefix+' duplicate key')
 out=d[['key','patient_id','eye_norm','dr_grade']].copy();out['y_true']=d['direct_target_geq2'] if 'direct_target_geq2' in d else d['y_true'];out[prefix+'_prob']=d[prob];out[prefix+'_pred']=d[pred].astype(int);return out
def metric(y,q,p=None):
 tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel());r={'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn),'specificity':tn/(tn+fp),'f1':2*tp/(2*tp+fp+fn),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
 if p is not None:r.update(auroc=float(roc_auc_score(y,p)),brier=float(brier_score_loss(y,p)),nll=float(log_loss(y,p,labels=[0,1])))
 return r
def comparison(a,base,cand):
 y=a.y_true.to_numpy(int);b=a[base+'_pred'].to_numpy(int);c=a[cand+'_pred'].to_numpy(int);bt=b==y;ct=c==y
 r={'correction':int((~bt&ct).sum()),'harm':int((bt&~ct).sum()),'net_correction':int((~bt&ct).sum()-(bt&~ct).sum()),'double_fault':int((~bt&~ct).sum()),'disagreement':int((b!=c).sum())}
 for name,mask in [('positive',y==1),('negative',y==0),('grade2',a.dr_grade.to_numpy()==2)]:
  r[name]={'correction':int((~bt&ct&mask).sum()),'harm':int((bt&~ct&mask).sum()),'net':int((~bt&ct&mask).sum()-(bt&~ct&mask).sum())}
 # patient max binary, subgroup
 pt=a.groupby('patient_id').agg(y_true=('y_true','max'),base=(base+'_pred','max'),cand=(cand+'_pred','max'),positive_eyes=('y_true','sum'))
 pbt=pt['base'].to_numpy()==pt.y_true.to_numpy();pct=pt['cand'].to_numpy()==pt.y_true.to_numpy();r['patient']={'correction':int((~pbt&pct).sum()),'harm':int((pbt&~pct).sum()),'net':int((~pbt&pct).sum()-(pbt&~pct).sum())}
 uni=pt.positive_eyes.to_numpy()==1;r['unilateral']={'correction':int((~pbt&pct&uni).sum()),'harm':int((pbt&~pct&uni).sum()),'net':int((~pbt&pct&uni).sum()-(pbt&~pct&uni).sum())}
 return r
def enrich(a,prefix):
 y=a.y_true.to_numpy(int);q=a[prefix+'_pred'].to_numpy(int);p=a[prefix+'_prob'].to_numpy(float);r=metric(y,q,p)
 r['grades']={}
 for g,s in a.groupby('dr_grade'):
  r['grades'][str(int(g))]={'n':len(s),'positive_rate':float(s[prefix+'_pred'].mean()),'fn':int(((s.y_true==1)&(s[prefix+'_pred']==0)).sum()),'fp':int(((s.y_true==0)&(s[prefix+'_pred']==1)).sum())}
 pt=a.groupby('patient_id').agg(y_true=('y_true','max'),prob=(prefix+'_prob','max'),pred=(prefix+'_pred','max'),positive_eyes=('y_true','sum'));r['patient']=metric(pt.y_true.to_numpy(int),pt.pred.to_numpy(int),pt.prob.to_numpy(float));r['unilateral']={'n':int((pt.positive_eyes==1).sum()),'recall':float(pt.loc[pt.positive_eyes==1,'pred'].mean())};r['bilateral']={'n':int((pt.positive_eyes==2).sum()),'recall':float(pt.loc[pt.positive_eyes==2,'pred'].mean())};return r
def main():
 report={'protocol':'TWOSTAGE_VS_DIRECT_S42_V1','decision':'FAIL','validation_only':True,'internal_access':False,'external_access':False,'models':{}}
 try:
  for model,s in SPECS.items():
   if not s['two'].exists():raise FileNotFoundError(s['two'])
   dp=next((p for p in s['direct_candidates'] if p.exists()),None)
   if dp is None:raise FileNotFoundError(model+' direct prediction missing')
   td=pd.read_csv(s['two']);dd=pd.read_csv(dp);prob=next(x for x in s['direct_prob'] if x in dd);pred=next(x for x in s['direct_pred'] if x in dd)
   direct=prep(dd,'direct',prob,pred);base=prep(td,'hard','p_soft','pred_hard') # replace probability below
   # build aligned from raw two-stage with 3 methods
   raw=td.copy();raw['patient_id']=pd.to_numeric(raw.patient_id).astype('int64');raw['eye_norm']=raw.eye.map(norm_eye);raw['key']=raw.patient_id.astype(str)+'|'+raw.eye_norm
   two=raw[['key','patient_id','eye_norm','dr_grade','direct_target_geq2','p_soft','pred_hard','pred_soft']].rename(columns={'direct_target_geq2':'y_true','p_soft':'soft_prob','pred_hard':'hard_pred','pred_soft':'soft_pred'})
   # hard score is min centered? use binary as score only; patient AUROC not meaningful, metrics no AUC for hard. for common function assign hard_prob=hard_pred
   two['hard_prob']=two.hard_pred.astype(float)
   a=direct.merge(two,on=['key','patient_id','eye_norm','dr_grade','y_true'],validate='one_to_one')
   if len(a)!=7026:raise RuntimeError(model+f' alignment {len(a)}')
   m={'input_sha256':{'direct':sha(dp),'two_stage':sha(s['two'])},'n':len(a)}
   for prefix in ['direct','hard','soft']:m[prefix]=enrich(a,prefix)
   m['hard_vs_direct']=comparison(a,'direct','hard');m['soft_vs_direct']=comparison(a,'direct','soft')
   # pre-fixed gate based on Validation: improvement OR near-equivalent with safety benefit
   df1h=m['hard']['f1']-m['direct']['f1'];df1s=m['soft']['f1']-m['direct']['f1'];dauch=(m['hard'].get('auroc',0)-m['direct']['auroc']);daus=m['soft']['auroc']-m['direct']['auroc']
   def gate(method,df1,dau):
    x=m[method];d=m['direct'];safety=(x['grades']['2']['positive_rate']>d['grades']['2']['positive_rate'] or x['patient']['recall']>d['patient']['recall'] or x['unilateral']['recall']>d['unilateral']['recall'])
    if df1>0 and (method=='hard' or dau>=-0.003):return 'PASS_REVIEW'
    if df1>=-0.005 and (method=='hard' or dau>=-0.003) and safety:return 'CONDITIONAL_PASS_REVIEW'
    return 'FAIL_BASE_RECIPE'
   m['gate']={'hard':gate('hard',df1h,dauch),'soft':gate('soft',df1s,daus),'delta_f1':{'hard':df1h,'soft':df1s},'delta_auroc':{'soft':daus}}
   a.to_csv(OUT/f'{model.upper()}_DIRECT_HARD_SOFT_ALIGNED_VALIDATION.csv',index=False);report['models'][model]=m
  report['decision']='PASS_ANALYSIS_COMPLETE_REVIEW_LIMITED_STAGE1_IMPROVEMENT'
 except Exception as e:report['fatal_error']=repr(e);report['traceback']=traceback.format_exc()
 (OUT/'TWOSTAGE_VS_DIRECT_S42_ANALYSIS.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));print(json.dumps(report,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':main()
