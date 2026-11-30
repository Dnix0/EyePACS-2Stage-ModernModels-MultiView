from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix,roc_auc_score,brier_score_loss,log_loss
ROOT=Path(__file__).resolve().parent;M=ROOT/'data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv';OUT=ROOT/'analysis_twostage_oneclick_s42_validation_v1';OUT.mkdir(exist_ok=True)

def exact(y,p):
 o=np.argsort(-p);ys=y[o];ps=p[o];tp=np.cumsum(ys==1);fp=np.cumsum(ys==0);fn=y.sum()-tp;last=np.r_[ps[:-1]!=ps[1:],True];i=np.where(last)[0];f=2*tp[i]/np.maximum(1,2*tp[i]+fp[i]+fn[i]);r=tp[i]/np.maximum(1,tp[i]+fn[i]);b=np.lexsort((ps[i],-r,-f))[0];return float(ps[i][b])
def met(y,p,t):
 q=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel());return {'threshold':t,'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn),'specificity':tn/(tn+fp),'f1':2*tp/(2*tp+fp+fn),'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def main():
 man=pd.read_csv(M);sc='split';va=man[man[sc].str.lower().isin(['val','valid','validation'])].copy();key=['patient_id','eye'];results={}
 for model in ['maxvit','swinv2']:
  s1=pd.read_csv(ROOT/f'outputs_{model}_stage1_s42_oneclick_v1/best_f1_full_validation_predictions.csv').rename(columns={'probability':'p1'})
  s2=pd.read_csv(ROOT/f'outputs_{model}_stage2_s42_oneclick_v1/best_f1_full_validation_predictions.csv').rename(columns={'probability':'p2'})
  d=va.merge(s1[key+['p1']],on=key,validate='one_to_one').merge(s2[key+['p2']],on=key,validate='one_to_one')
  y=d.direct_target_geq2.astype(int).to_numpy();p1=d.p1.to_numpy();p2=d.p2.to_numpy()
  b1=json.load(open(ROOT/f'outputs_{model}_stage1_s42_oneclick_v1/best_f1_metrics.json'))['threshold'];b2=json.load(open(ROOT/f'outputs_{model}_stage2_s42_oneclick_v1/best_f1_metrics.json'))['threshold']
  hard=((p1>=b1)&(p2>=b2)).astype(int);soft=p1*p2;ts=exact(y,soft)
  def frompred(q):
   tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel());return {'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp),'recall':tp/(tp+fn),'specificity':tn/(tn+fp),'f1':2*tp/(2*tp+fp+fn),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
  eligible=d.stage2_eligible.astype(int).to_numpy()==1;oracle_y=y[eligible];oracle_p=p2[eligible];to=exact(oracle_y,oracle_p)
  stage1_drop=(y==1)&(p1<b1);stage2_fn=(y==1)&(p1>=b1)&(p2<b2)
  summary={'stage1_threshold':b1,'stage2_threshold':b2,'hard':frompred(hard),'soft_product':met(y,soft,ts),'oracle_stage2':met(oracle_y,oracle_p,to),'error_propagation':{'referable_total':int(y.sum()),'stage1_dropped_referable':int(stage1_drop.sum()),'stage1_dropped_grade2':int(((d.dr_grade.to_numpy()==2)&stage1_drop).sum()),'stage2_fn_after_stage1_pass':int(stage2_fn.sum())}}
  d['p_stage1']=p1;d['p_stage2']=p2;d['p_soft']=soft;d['pred_hard']=hard;d['pred_soft']=(soft>=ts).astype(int);d.to_csv(OUT/f'{model.upper()}_S42_TWOSTAGE_VALIDATION.csv',index=False);results[model]=summary
 (OUT/'TWOSTAGE_ONECLICK_S42_VALIDATION_ANALYSIS.json').write_text(json.dumps({'protocol':'TWOSTAGE_ONECLICK_S42_VALIDATION_V1','decision':'PASS_TO_REVIEW_DIRECT_COMPARISON','internal_access':False,'external_access':False,'results':results},indent=2));print(json.dumps(results,indent=2))
if __name__=='__main__':main()
