from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_maxvit_direct_high_sensitivity_v1'; OUT.mkdir(exist_ok=True)
TARGET_RECALL=0.90
ORIGINAL_THRESHOLD=0.4975006282329559
SEEDS=[42,1234,2025]
VAL_DIRS={42:'outputs_maxvit_base384_direct_s42_b8w4_v1',1234:'outputs_maxvit_base384_direct_s1234_b8w4_v1',2025:'outputs_maxvit_base384_direct_s2025_b8w4_v1'}
MESSIDOR_CANDIDATES=[ROOT/'evaluation_external_messidor2_20261024'/'MAXVIT_MESSIDOR2_PREDICTIONS.csv',ROOT/'MAXVIT_MESSIDOR2_PREDICTIONS.csv']

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def find_val(seed):
 folder=ROOT/VAL_DIRS[seed]
 names=['best_f1_validation_predictions.csv','best_f1_validation_predictions_with_metadata.csv']
 if seed==42:names=['best_f1_validation_predictions.csv','best_f1_validation_predictions_maxvit.csv']+names
 for n in dict.fromkeys(names):
  p=folder/n
  if p.exists():return p
 fs=list(folder.glob('*validation*prediction*.csv'))
 if len(fs)==1:return fs[0]
 raise FileNotFoundError(f'Cannot uniquely locate Direct Validation prediction for seed {seed}: {fs}')

def cols(d):
 key=next((x for x in ['manifest_row','image','image_name','image_path'] if x in d),None)
 y=next((x for x in ['y_true','direct_target_geq2'] if x in d),None)
 p=next((x for x in ['probability','y_prob','prob'] if x in d),None)
 if not all([key,y,p]):raise KeyError(f'Unsupported columns: {d.columns.tolist()}')
 return key,y,p

def highest_threshold_for_recall(y,p,target):
 # Threshold at the target positive-score order statistic. Highest t with recall >= target.
 pos=np.sort(p[y==1])[::-1]; k=int(np.ceil(target*len(pos))); return float(pos[k-1])

def metrics(y,p,t):
 z=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,z,labels=[0,1]).ravel())
 return {'threshold':float(t),'n':len(y),'accuracy':(tn+tp)/len(y),'precision':precision_score(y,z,zero_division=0),'recall':recall_score(y,z,zero_division=0),'specificity':tn/(tn+fp),'f1':f1_score(y,z,zero_division=0),'auroc':roc_auc_score(y,p),'brier':brier_score_loss(y,p),'nll':log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1]),'tn':tn,'fp':fp,'fn':fn,'tp':tp,'predicted_positive':int(z.sum())}

def enrich(m,d,p,t,pid):
 z=(p>=t).astype(int)
 for g in sorted(d.dr_grade.dropna().unique()):
  q=d.dr_grade.eq(g).to_numpy();m[f'grade{int(g)}_n']=int(q.sum());m[f'grade{int(g)}_positive_rate']=float(z[q].mean())
 pat=pd.DataFrame({'pid':d[pid].astype(str),'y':d.direct_target_geq2.astype(int),'p':p}).groupby('pid').agg(y=('y','max'),p=('p','max'))
 pm=metrics(pat.y.to_numpy(),pat.p.to_numpy(),t);m['patient_n']=len(pat);m['patient_recall']=pm['recall'];m['patient_specificity']=pm['specificity'];m['patient_f1']=pm['f1'];m['patient_fn']=pm['fn'];m['patient_fp']=pm['fp']
 return m

# Build official Direct 3-seed Validation mean from official per-seed files.
frames=[]; inputs={}
for s in SEEDS:
 path=find_val(s);d=pd.read_csv(path);key,yc,pc=cols(d);x=d[[key,yc,pc]].rename(columns={yc:'y',pc:f'p{s}'})
 if x[key].duplicated().any():raise RuntimeError(f'Duplicate key seed {s}')
 frames.append((key,x));inputs[f'validation_seed{s}']={'path':str(path),'sha256':sha(path)}
key=frames[0][0]; merged=frames[0][1]
for k,x in frames[1:]:
 if k!=key:raise RuntimeError(f'Key mismatch {key} vs {k}')
 merged=merged.merge(x,on=[key,'y'],how='inner',validate='one_to_one')
if len(merged)!=7026:raise RuntimeError(f'Validation alignment N={len(merged)}')
merged['p_direct_mean3']=merged[[f'p{s}' for s in SEEDS]].mean(axis=1)
yv=merged.y.astype(int).to_numpy();pv=merged.p_direct_mean3.to_numpy(float)
high_t=highest_threshold_for_recall(yv,pv,TARGET_RECALL)
val_old=metrics(yv,pv,ORIGINAL_THRESHOLD);val_high=metrics(yv,pv,high_t)
if val_high['recall']+1e-12<TARGET_RECALL:raise RuntimeError('Recall target not achieved')

mpath=next((p for p in MESSIDOR_CANDIDATES if p.exists()),None)
if mpath is None:raise FileNotFoundError(f'Messidor prediction not found: {MESSIDOR_CANDIDATES}')
md=pd.read_csv(mpath);required=['direct_target_geq2','dr_grade','p_direct_mean3','patient_id_external']
miss=set(required)-set(md.columns)
if miss:raise KeyError(f'Messidor columns missing: {miss}')
if len(md)!=1744:raise RuntimeError(f'Messidor N={len(md)}')
ym=md.direct_target_geq2.astype(int).to_numpy();pm=md.p_direct_mean3.to_numpy(float)
old=enrich(metrics(ym,pm,ORIGINAL_THRESHOLD),md,pm,ORIGINAL_THRESHOLD,'patient_id_external')
high=enrich(metrics(ym,pm,high_t),md,pm,high_t,'patient_id_external')

# Save comparison and row predictions. Original locked lineage is retained unchanged.
row=md.copy();row['pred_original_f1_locked']=(pm>=ORIGINAL_THRESHOLD).astype(int);row['pred_validation_recall90_locked']=(pm>=high_t).astype(int);row['change_original_to_recall90']=row.pred_validation_recall90_locked-row.pred_original_f1_locked
row.to_csv(OUT/'MAXVIT_MESSIDOR2_ORIGINAL_VS_VALIDATION_RECALL90_PREDICTIONS.csv',index=False,float_format='%.17g')
comparison=pd.DataFrame([
 {'dataset':'EyePACS Validation','operating_point':'Original F1 locked',**val_old},
 {'dataset':'EyePACS Validation','operating_point':'Validation Recall>=0.90 locked',**val_high},
 {'dataset':'Messidor-2','operating_point':'Original F1 locked',**old},
 {'dataset':'Messidor-2','operating_point':'Validation Recall>=0.90 locked',**high},
])
comparison.to_csv(OUT/'MAXVIT_DIRECT_OPERATING_POINT_COMPARISON.csv',index=False)
grade=[]
for g in sorted(md.dr_grade.unique()):
 q=md.dr_grade.eq(g).to_numpy();grade.append({'grade':int(g),'n':int(q.sum()),'mean_probability':float(pm[q].mean()),'original_positive_rate':float((pm[q]>=ORIGINAL_THRESHOLD).mean()),'recall90_positive_rate':float((pm[q]>=high_t).mean()),'delta':float((pm[q]>=high_t).mean()-(pm[q]>=ORIGINAL_THRESHOLD).mean())})
pd.DataFrame(grade).to_csv(OUT/'MAXVIT_MESSIDOR2_GRADEWISE_OPERATING_POINT_COMPARISON.csv',index=False)
lock={'decision':'LOCKED_SUPPLEMENTARY_SENSITIVITY_ANALYSIS','threshold_source':'EyePACS Validation only','rule':'highest threshold achieving image-level Recall >= 0.90','target_recall':TARGET_RECALL,'original_f1_threshold':ORIGINAL_THRESHOLD,'validation_recall90_threshold':high_t,'external_labels_used_for_threshold_selection':False,'original_lineage_replaced':False,'validation_metrics':{'original':val_old,'recall90':val_high},'messidor2_metrics':{'original':old,'recall90':high},'input_sha256':{**inputs,'messidor2_predictions':{'path':str(mpath),'sha256':sha(mpath)}},'prohibited':['Do not replace the original locked result','Do not tune this threshold on Messidor-2, IDRiD, or APTOS','Apply the same threshold to all external datasets if reported']}
(OUT/'MAXVIT_DIRECT_VALIDATION_RECALL90_OPERATING_POINT_LOCK.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
print(json.dumps({'PASS':True,'output':str(OUT),'validation_recall90_threshold':high_t,'validation_original':val_old,'validation_recall90':val_high,'messidor_original':old,'messidor_recall90':high},indent=2))
