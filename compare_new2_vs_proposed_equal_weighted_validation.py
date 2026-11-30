from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss, log_loss
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parent
MAX=ROOT/'MAXVIT_3SEED_MEAN_PROBABILITY_VALIDATION.csv'
SV=ROOT/'SWINV2_3SEED_MEAN_PROBABILITY_VALIDATION.csv'
MV=ROOT/'outputs_swinv2_mv_equalmean_twostage_3seed_validation_final'/'SWINV2_MV_3SEED_FULLVAL_ALIGNED_PREDICTIONS.csv'
OUT=ROOT/'analysis_new2_vs_proposed_equal_weighted_validation'
OUT.mkdir(exist_ok=True)
# Only two pre-declared rules. No weight grid/search.
RULES={'equal_50_50':(0.50,0.50),'fixed_maxvit60_partner40':(0.60,0.40)}
META=['image','patient_id','eye','dr_grade','stage1_target_geq1','stage2_eligible','direct_target_geq2']

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def threshold(y,p):
 o=np.argsort(-p,kind='mergesort'); ys=y[o]; ps=p[o]; tp=np.cumsum(ys==1); fp=np.cumsum(ys==0); P=int(y.sum()); cut=np.r_[np.where(ps[:-1]!=ps[1:])[0],len(ps)-1]
 TP=tp[cut]; FP=fp[cut]; FN=P-TP; th=ps[cut]
 f=np.divide(2*TP,2*TP+FP+FN,out=np.zeros(len(cut)),where=(2*TP+FP+FN)>0); r=TP/P
 i=np.lexsort((th,-r,-f))[0]; return float(th[i])

def ece(y,p,bins=15):
 edges=np.linspace(0,1,bins+1); z=0
 for i in range(bins):
  m=(p>=edges[i]) & ((p<edges[i+1]) if i<bins-1 else (p<=edges[i+1]))
  if m.any():z+=m.mean()*abs(y[m].mean()-p[m].mean())
 return float(z)

def metric(y,p,pred,t=None):
 tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 return {'threshold':t,'n':len(y),'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'specificity':tn/(tn+fp),'f1':f1_score(y,pred,zero_division=0),'auroc':roc_auc_score(y,p) if p is not None else None,'brier':brier_score_loss(y,p) if p is not None else None,'nll':log_loss(y,np.clip(p,1e-7,1-1e-7)) if p is not None else None,'ece15':ece(y,p) if p is not None else None,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def addclinical(m,d,pred,y):
 for g in [0,1,2,3,4]:
  q=d.dr_grade.eq(g).to_numpy(); m[f'grade{g}_positive_rate']=float(pred[q].mean()); m[f'grade{g}_n']=int(q.sum())
 pat=pd.DataFrame({'patient_id':d.patient_id.astype(str),'y':y,'pred':pred}).groupby('patient_id').agg(y=('y','max'),pred=('pred','max'))
 pos=pat.y.eq(1); m['patient_n']=len(pat);m['patient_recall']=float(pat.loc[pos,'pred'].mean());m['patient_fn']=int((pat.loc[pos,'pred']==0).sum())
 return m

def paired(base,cand,y,patient_ids,seed=20261116,B=5000):
 bc=(base==y); cc=(cand==y); correction=int((~bc&cc).sum()); harm=int((bc&~cc).sum()); discord=correction+harm
 pm=pd.DataFrame({'pid':patient_ids.astype(str),'y':y,'b':base,'c':cand}).groupby('pid').agg(y=('y','max'),b=('b','max'),c=('c','max'))
 pbc=pm.b.eq(pm.y); pcc=pm.c.eq(pm.y); pc=int((~pbc&pcc).sum()); ph=int((pbc&~pcc).sum())
 rng=np.random.default_rng(seed); ids=pm.index.to_numpy(); vals=[]
 for _ in range(B):
  s=pm.loc[rng.choice(ids,len(ids),replace=True)]
  vals.append(f1_score(s.y,s.c,zero_division=0)-f1_score(s.y,s.b,zero_division=0))
 return {'image_correction':correction,'image_harm':harm,'image_net':correction-harm,'mcnemar_exact_p':float(binomtest(min(correction,harm),discord,.5).pvalue) if discord else 1.0,'patient_correction':pc,'patient_harm':ph,'patient_net':pc-ph,'patient_cluster_bootstrap_f1_diff_mean':float(np.mean(vals)),'patient_cluster_bootstrap_f1_diff_ci95':[float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]}

mx=pd.read_csv(MAX).sort_values('image').reset_index(drop=True);sv=pd.read_csv(SV).sort_values('image').reset_index(drop=True);mv=pd.read_csv(MV).sort_values('image').reset_index(drop=True)
for name,d in [('MaxViT',mx),('SwinV2SV',sv),('SwinV2MV',mv)]:
 if len(d)!=7026 or d.image.duplicated().any():raise ValueError(f'{name} row/duplicate failure')
for c in META:
 if not mx[c].equals(sv[c]) or not mx[c].equals(mv[c]):raise ValueError(f'alignment failure: {c}')
y=mx.direct_target_geq2.astype(int).to_numpy(); eligible=mx.stage2_eligible.eq(1).to_numpy()
# normalize MV column names
mv1=mv.p_stage1_mean_3seed.to_numpy();mv2=mv.p_stage2_fullval_mean_3seed.to_numpy()
models={'New2_SV':(sv.p1_mean3.to_numpy(),sv.p2_mean3.to_numpy()),'Proposed_SV_MV':(mv1,mv2)}
max1=mx.p1_mean3.to_numpy();max2=mx.p2_mean3.to_numpy()
rows=[];preds={};detail=mx[META].copy()
for rule,(wm,wp) in RULES.items():
 for model,(partner1,partner2) in models.items():
  p1=wm*max1+wp*partner1;p2=wm*max2+wp*partner2
  t1=threshold(mx.stage1_target_geq1.astype(int).to_numpy(),p1)
  t2=threshold(mx.loc[eligible,'stage2_target_geq2'].astype(int).to_numpy(),p2[eligible])
  hard=((p1>=t1)&(p2>=t2)).astype(int);soft=p1*p2;ts=threshold(y,soft);sp=(soft>=ts).astype(int)
  prefix=f'{model}__{rule}';detail[prefix+'__p1']=p1;detail[prefix+'__p2']=p2;detail[prefix+'__soft']=soft;detail[prefix+'__hard']=hard;detail[prefix+'__soft_pred']=sp
  for path,p,pred,t in [('Hard',None,hard,None),('Soft',soft,sp,ts)]:
   m=addclinical(metric(y,p,pred,t),mx,pred,y);m.update({'model':model,'rule':rule,'maxvit_weight':wm,'partner_weight':wp,'path':path,'stage1_threshold':t1,'stage2_threshold':t2});rows.append(m);preds[(model,rule,path)]=pred
# paired Proposed vs matched New2
paired_out={}
for rule in RULES:
 for path in ['Hard','Soft']:
  paired_out[f'{rule}__{path}']=paired(preds[('New2_SV',rule,path)],preds[('Proposed_SV_MV',rule,path)],y,mx.patient_id)

res=pd.DataFrame(rows)
res.to_csv(OUT/'NEW2_VS_PROPOSED_EQUAL_WEIGHTED_VALIDATION_METRICS.csv',index=False)
detail.to_csv(OUT/'NEW2_VS_PROPOSED_EQUAL_WEIGHTED_ALIGNED_PREDICTIONS.csv',index=False,float_format='%.17g')
summary={'decision':'ANALYSIS_COMPLETE_NO_WEIGHT_GRID','scope':'Validation only','rules':RULES,'alignment':'PASS','input_sha256':{'maxvit':sha(MAX),'swinv2_sv':sha(SV),'swinv2_mv':sha(MV)},'paired_proposed_vs_new2':paired_out,'warning':'Equal 50:50 and one fixed MaxViT-favoring 60:40 rule only. Do not choose a new weight after protected or external evaluation.'}
(OUT/'NEW2_VS_PROPOSED_EQUAL_WEIGHTED_VALIDATION_SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(res[['model','rule','path','f1','recall','specificity','auroc','grade2_positive_rate','patient_recall','patient_fn','stage1_threshold','stage2_threshold','threshold']].to_string(index=False))
print(json.dumps(paired_out,indent=2))
