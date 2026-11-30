from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score

ROOT=Path(__file__).resolve().parent
def first_existing(paths):
 for p in paths:
  if p.is_file(): return p
 return paths[0]
MX=first_existing([
 ROOT/'evaluation_external_idrid_official_test_20261024'/'MAXVIT_IDRID_OFFICIAL_TEST_PREDICTIONS.csv',
 ROOT/'statistical_inputs'/'MAXVIT_IDRID_OFFICIAL_TEST_PREDICTIONS.csv',
 ROOT/'MAXVIT_IDRID_OFFICIAL_TEST_PREDICTIONS.csv'])
SV=first_existing([
 ROOT/'evaluation_external_idrid_official_test_20261024'/'SWINV2_IDRID_OFFICIAL_TEST_PREDICTIONS.csv',
 ROOT/'statistical_inputs'/'SWINV2_IDRID_OFFICIAL_TEST_PREDICTIONS.csv',
 ROOT/'SWINV2_IDRID_OFFICIAL_TEST_PREDICTIONS.csv'])
PP=first_existing([
 ROOT/'evaluation_external_idrid_proposed_locked_v1'/'PROPOSED_EQUAL_50_50_IDRID_OFFICIAL_TEST_LOCKED_PREDICTIONS.csv',
 ROOT/'PROPOSED_EQUAL_50_50_IDRID_OFFICIAL_TEST_LOCKED_PREDICTIONS.csv'])
OUT=ROOT/'analysis_idrid_new2_vs_proposed_locked_v1';OUT.mkdir(exist_ok=True)
T={'n1':0.42719353238741553,'n2':0.47837778429190314,'ns':0.5018836329709694}

def metrics(y,pred,score=None):
 tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 r={'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'specificity':tn/(tn+fp) if tn+fp else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,'tn':tn,'fp':fp,'fn':fn,'tp':tp}
 if score is not None:r.update(auroc=float(roc_auc_score(y,score)),auprc=float(average_precision_score(y,score)))
 return r

def main():
 for p in [MX,SV,PP]:
  if not p.is_file():raise FileNotFoundError(p)
 mx=pd.read_csv(MX).sort_values('image_id').reset_index(drop=True)
 sv=pd.read_csv(SV).sort_values('image_id').reset_index(drop=True)
 pp=pd.read_csv(PP).sort_values('image_id').reset_index(drop=True)
 for d in [sv,pp]:
  if not mx.image_id.astype(str).equals(d.image_id.astype(str)):raise RuntimeError('image_id alignment failed')
  for c in ['dr_grade','direct_target_geq2','stage1_target_geq1','stage2_eligible','stage2_target_geq2']:
   if not mx[c].equals(d[c]):raise RuntimeError(f'{c} alignment failed')
 y=mx.direct_target_geq2.astype(int).to_numpy();g=mx.dr_grade.astype(int).to_numpy()
 n1=.5*(mx.p_stage1_mean3.to_numpy()+sv.p_stage1_mean3.to_numpy())
 n2=.5*(mx.p_stage2_mean3.to_numpy()+sv.p_stage2_mean3.to_numpy())
 ns=n1*n2;nh=((n1>=T['n1'])&(n2>=T['n2'])).astype(int);nsp=(ns>=T['ns']).astype(int)
 ph=pp.pred_proposed_hard.astype(int).to_numpy();ps=pp.pred_proposed_soft.astype(int).to_numpy();pscore=pp.p_proposed_soft.to_numpy()
 rows=[];paired={}
 for path,a,b,ascore,bscore in [('Hard',nh,ph,None,None),('Soft',nsp,ps,ns,pscore)]:
  ac=a==y;bc=b==y;cor=(~ac)&bc;harm=ac&(~bc);disc=int(cor.sum()+harm.sum());pv=float(binomtest(int(cor.sum()),disc,.5).pvalue) if disc else 1.
  paired[path]={'correction':int(cor.sum()),'harm':int(harm.sum()),'net':int(cor.sum()-harm.sum()),'discordant':disc,'mcnemar_exact_p':pv}
  for grade in range(5):
   q=g==grade
   paired[path][f'grade{grade}']={'n':int(q.sum()),'new2_positive':int(a[q].sum()),'proposed_positive':int(b[q].sum()),'correction':int((cor&q).sum()),'harm':int((harm&q).sum())}
  for model,pred,score in [('New-2',a,ascore),('Proposed',b,bscore)]:
   r={'path':path,'model':model,**metrics(y,pred,score)}
   for grade in range(5):
    q=g==grade;r[f'grade{grade}_n']=int(q.sum());r[f'grade{grade}_positive_n']=int(pred[q].sum());r[f'grade{grade}_positive_rate']=float(pred[q].mean())
   rows.append(r)
 out=mx[['dataset','official_split','image_id','dr_grade','direct_target_geq2']].copy()
 out['p_new2_stage1']=n1;out['p_new2_stage2']=n2;out['p_new2_soft']=ns;out['pred_new2_hard']=nh;out['pred_new2_soft']=nsp
 out['p_proposed_stage1']=pp.p_proposed_stage1;out['p_proposed_stage2']=pp.p_proposed_stage2;out['p_proposed_soft']=pscore;out['pred_proposed_hard']=ph;out['pred_proposed_soft']=ps
 out.to_csv(OUT/'IDRID_NEW2_VS_PROPOSED_ALIGNED_PREDICTIONS.csv',index=False,float_format='%.17g')
 pd.DataFrame(rows).to_csv(OUT/'IDRID_NEW2_VS_PROPOSED_METRICS.csv',index=False)
 audit={'decision':'PASS','input_paths':{'maxvit':str(MX),'swinv2_sv':str(SV),'proposed':str(PP)},'n':len(mx),'thresholds_new2':T,'paired':paired,'external_label_selection':False}
 (OUT/'IDRID_NEW2_VS_PROPOSED_PAIRED_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
