from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, f1_score
ROOT=Path(__file__).resolve().parent

def first(paths):
 for p in paths:
  if p.is_file():return p
 return paths[0]
MX=first([ROOT/'evaluation_external_messidor2_20261024'/'MAXVIT_MESSIDOR2_PREDICTIONS.csv',ROOT/'statistical_inputs'/'MAXVIT_MESSIDOR2_PREDICTIONS.csv',ROOT/'MAXVIT_MESSIDOR2_PREDICTIONS.csv'])
SV=first([ROOT/'evaluation_external_messidor2_20261024'/'SWINV2_MESSIDOR2_PREDICTIONS.csv',ROOT/'statistical_inputs'/'SWINV2_MESSIDOR2_PREDICTIONS.csv',ROOT/'SWINV2_MESSIDOR2_PREDICTIONS.csv'])
PP=first([ROOT/'evaluation_external_messidor2_proposed_locked_v1'/'PROPOSED_EQUAL_50_50_MESSIDOR2_LOCKED_PREDICTIONS.csv',ROOT/'PROPOSED_EQUAL_50_50_MESSIDOR2_LOCKED_PREDICTIONS.csv'])
OUT=ROOT/'analysis_messidor2_new2_vs_proposed_locked_v1';OUT.mkdir(exist_ok=True)
T={'n1':0.42719353238741553,'n2':0.47837778429190314,'ns':0.5018836329709694};B=5000

def metrics(y,pred,score=None):
 tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel());r={'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'tn':tn,'fp':fp,'fn':fn,'tp':tp}
 if score is not None:r.update(auroc=float(roc_auc_score(y,score)),auprc=float(average_precision_score(y,score)))
 return r

def patient_frame(d,pred,score):
 z=pd.DataFrame({'pid':d.patient_id_external.astype(str),'y':d.direct_target_geq2.astype(int),'pred':pred,'score':score}).groupby('pid').agg(y=('y','max'),pred=('pred','max'),score=('score','max'))
 return z

def main():
 for p in [MX,SV,PP]:
  if not p.is_file():raise FileNotFoundError(p)
 mx=pd.read_csv(MX).sort_values('image_id').reset_index(drop=True);sv=pd.read_csv(SV).sort_values('image_id').reset_index(drop=True);pp=pd.read_csv(PP).sort_values('image_id').reset_index(drop=True)
 for d in [sv,pp]:
  if not mx.image_id.astype(str).equals(d.image_id.astype(str)):raise RuntimeError('image alignment failed')
  for c in ['dr_grade','direct_target_geq2','stage1_target_geq1','stage2_eligible','stage2_target_geq2','patient_id_external']:
   if not mx[c].fillna(-9).equals(d[c].fillna(-9)):raise RuntimeError(f'{c} alignment failed')
 y=mx.direct_target_geq2.astype(int).to_numpy();g=mx.dr_grade.astype(int).to_numpy();pid=mx.patient_id_external.astype(str)
 n1=.5*(mx.p_stage1_mean3.to_numpy()+sv.p_stage1_mean3.to_numpy());n2=.5*(mx.p_stage2_mean3.to_numpy()+sv.p_stage2_mean3.to_numpy());ns=n1*n2;nh=((n1>=T['n1'])&(n2>=T['n2'])).astype(int);nsp=(ns>=T['ns']).astype(int)
 ph=pp.pred_proposed_hard.astype(int).to_numpy();ps=pp.pred_proposed_soft.astype(int).to_numpy();pscore=pp.p_proposed_soft.to_numpy()
 rows=[];paired={}
 rng=np.random.default_rng(20261117)
 for path,a,b,ascore,bscore in [('Hard',nh,ph,nh.astype(float),ph.astype(float)),('Soft',nsp,ps,ns,pscore)]:
  ac=a==y;bc=b==y;cor=(~ac)&bc;harm=ac&(~bc);disc=int(cor.sum()+harm.sum())
  pa=patient_frame(mx,a,ascore);pb=patient_frame(mx,b,bscore)
  if not pa.index.equals(pb.index) or not pa.y.equals(pb.y):raise RuntimeError('patient alignment failed')
  pac=pa['pred'].to_numpy()==pa.y.to_numpy();pbc=pb['pred'].to_numpy()==pb.y.to_numpy();pcor=(~pac)&pbc;pharm=pac&(~pbc);pdisc=int(pcor.sum()+pharm.sum())
  # patient-cluster bootstrap F1 difference Proposed-New2
  ids=np.arange(len(pa));diff=[]
  yy=pa.y.to_numpy();aa=pa['pred'].to_numpy();bb=pb['pred'].to_numpy()
  for _ in range(B):
   ix=rng.choice(ids,len(ids),replace=True);diff.append(f1_score(yy[ix],bb[ix],zero_division=0)-f1_score(yy[ix],aa[ix],zero_division=0))
  paired[path]={'image':{'correction':int(cor.sum()),'harm':int(harm.sum()),'net':int(cor.sum()-harm.sum()),'mcnemar_exact_p':float(binomtest(int(cor.sum()),disc,.5).pvalue) if disc else 1.0},'patient':{'n':len(pa),'correction':int(pcor.sum()),'harm':int(pharm.sum()),'net':int(pcor.sum()-pharm.sum()),'mcnemar_exact_p':float(binomtest(int(pcor.sum()),pdisc,.5).pvalue) if pdisc else 1.0,'bootstrap_f1_diff_mean':float(np.mean(diff)),'bootstrap_f1_diff_ci95':[float(np.quantile(diff,.025)),float(np.quantile(diff,.975))]}}
  for grade in range(5):
   q=g==grade;paired[path][f'grade{grade}']={'n':int(q.sum()),'new2_positive':int(a[q].sum()),'proposed_positive':int(b[q].sum()),'correction':int((cor&q).sum()),'harm':int((harm&q).sum())}
  for model,pred,score in [('New-2',a,None if path=='Hard' else ascore),('Proposed',b,None if path=='Hard' else bscore)]:
   r={'path':path,'model':model,**metrics(y,pred,score)}
   for grade in range(5):q=g==grade;r[f'grade{grade}_n']=int(q.sum());r[f'grade{grade}_positive_n']=int(pred[q].sum());r[f'grade{grade}_positive_rate']=float(pred[q].mean())
   pf=patient_frame(mx,pred,pred.astype(float) if score is None else score);pm=metrics(pf.y.to_numpy(),pf['pred'].to_numpy(),None if path=='Hard' else pf.score.to_numpy());r.update(patient_recall=pm['recall'],patient_specificity=pm['specificity'],patient_f1=pm['f1'],patient_fn=pm['fn'],patient_fp=pm['fp']);rows.append(r)
 base_cols=['image_id','patient_id_external','dr_grade','direct_target_geq2']
 if 'dataset' in mx.columns: base_cols=['dataset']+base_cols
 out=mx[base_cols].copy()
 if 'dataset' not in out.columns: out.insert(0,'dataset','Messidor-2')
 out['p_new2_stage1']=n1;out['p_new2_stage2']=n2;out['p_new2_soft']=ns;out['pred_new2_hard']=nh;out['pred_new2_soft']=nsp;out['p_proposed_stage1']=pp.p_proposed_stage1;out['p_proposed_stage2']=pp.p_proposed_stage2;out['p_proposed_soft']=pscore;out['pred_proposed_hard']=ph;out['pred_proposed_soft']=ps
 out.to_csv(OUT/'MESSIDOR2_NEW2_VS_PROPOSED_ALIGNED_PREDICTIONS.csv',index=False,float_format='%.17g');pd.DataFrame(rows).to_csv(OUT/'MESSIDOR2_NEW2_VS_PROPOSED_METRICS.csv',index=False)
 audit={'decision':'PASS','input_paths':{'maxvit':str(MX),'swinv2_sv':str(SV),'proposed':str(PP)},'n':len(mx),'patients':int(pid.nunique()),'thresholds_new2':T,'paired':paired,'external_label_selection':False}
 (OUT/'MESSIDOR2_NEW2_VS_PROPOSED_PAIRED_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
