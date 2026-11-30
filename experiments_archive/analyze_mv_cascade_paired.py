from pathlib import Path
import json, math
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parent
IN=ROOT/'outputs_swinv2_mv_equalmean_twostage_s42_validation_analysis_v1'/'MV_EQUALMEAN_FULLVAL_ALIGNED_PREDICTIONS.csv'
OUT=ROOT/'outputs_swinv2_mv_equalmean_twostage_s42_validation_analysis_v1'
DIRECT_METRICS=ROOT/'outputs_swinv2_mv_equalmean_direct_s42_v2opt_b4w4a4_batched'/'best_f1_metrics.json'
DIRECT_PRED=ROOT/'outputs_swinv2_mv_equalmean_direct_s42_v2opt_b4w4a4_batched'/'best_f1_validation_predictions.csv'
RNG=np.random.default_rng(20261112); NBOOT=5000

def met(y,pred,score=None):
 tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel()); return {'accuracy':(tn+tp)/len(y),'recall':tp/(tp+fn),'specificity':tn/(tn+fp),'f1':2*tp/(2*tp+fp+fn),'auroc':float(roc_auc_score(y,score)) if score is not None else np.nan,'grade2_recall':np.nan,'fn':fn,'fp':fp}
def holm(p):
 p=np.asarray(p,float); order=np.argsort(p); out=np.empty(len(p)); running=0
 for rank,idx in enumerate(order): running=max(running,(len(p)-rank)*p[idx]);out[idx]=min(1,running)
 return out

d=pd.read_csv(IN); y=d.direct_target_geq2.astype(int).to_numpy(); g=d.dr_grade.astype(int).to_numpy(); pats=d.patient_id.astype(str).to_numpy()
# Official direct prediction CSV is source of truth and audits evaluator reconstruction.
od=pd.read_csv(DIRECT_PRED).set_index('image').loc[d.image.astype(str)].reset_index(); off_pred=od.prediction.astype(int).to_numpy(); off_score=od.probability.to_numpy()
rec_pred=d.pred_direct_mv.astype(int).to_numpy(); mismatch=np.where(off_pred!=rec_pred)[0]
audit={'n':len(d),'official_vs_evaluator_direct_prediction_mismatch':int(len(mismatch)),'mismatch_images':d.iloc[mismatch].image.astype(str).tolist()[:20]}
json.dump(audit,open(OUT/'MV_DIRECT_RECALCULATION_AUDIT.json','w'),indent=2)
methods={'MV Direct official':(off_pred,off_score),'MV Hard':(d.pred_hard.astype(int).to_numpy(),None),'MV Soft':(d.pred_soft.astype(int).to_numpy(),d.p_soft_product.to_numpy())}
base=met(y,off_pred,off_score);base['grade2_recall']=float(off_pred[g==2].mean())
rows=[]; pairs=[]
unique=np.unique(pats); indices={p:np.where(pats==p)[0] for p in unique}
for name,(pred,score) in methods.items():
 m=met(y,pred,score);m['grade2_recall']=float(pred[g==2].mean()); rows.append({'method':name,**m})
 if name=='MV Direct official':continue
 corr=int(((off_pred!=y)&(pred==y)).sum()); harm=int(((off_pred==y)&(pred!=y)).sum()); raw=binomtest(min(corr,harm),corr+harm,0.5).pvalue if corr+harm else 1
 rec=[]
 for _ in range(NBOOT):
  sp=RNG.choice(unique,len(unique),replace=True); ix=np.concatenate([indices[p] for p in sp]); mb=met(y[ix],pred[ix],score[ix] if score is not None else None); bb=met(y[ix],off_pred[ix],off_score[ix]); mb['grade2_recall']=float(pred[ix][g[ix]==2].mean()) if np.any(g[ix]==2) else np.nan; bb['grade2_recall']=float(off_pred[ix][g[ix]==2].mean()) if np.any(g[ix]==2) else np.nan
  rec.append([mb[k]-bb[k] for k in ['accuracy','recall','specificity','f1','auroc','grade2_recall','fn']])
 a=np.asarray(rec,float)
 for j,k in enumerate(['accuracy','recall','specificity','f1','auroc','grade2_recall','fn']):
  pairs.append({'comparison':f'{name} - MV Direct official','metric':k,'difference':(m[k]-base[k]),'ci_low':float(np.nanpercentile(a[:,j],2.5)),'ci_high':float(np.nanpercentile(a[:,j],97.5))})
 rows[-1].update(correction_vs_direct=corr,harm_vs_direct=harm,net_correction=corr-harm,mcnemar_raw_p=raw)
# Holm over two comparisons
ps=[r.get('mcnemar_raw_p',np.nan) for r in rows if 'mcnemar_raw_p' in r];adj=holm(ps);z=0
for r in rows:
 if 'mcnemar_raw_p' in r:r['mcnemar_holm_p']=float(adj[z]);z+=1
pd.DataFrame(rows).to_csv(OUT/'MV_CASCADE_VS_DIRECT_METRICS_AND_MCNEMAR.csv',index=False)
pd.DataFrame(pairs).to_csv(OUT/'MV_CASCADE_VS_DIRECT_PATIENT_BOOTSTRAP_95CI.csv',index=False)
print(json.dumps(audit,indent=2));print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(pairs).to_string(index=False))
