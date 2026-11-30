from __future__ import annotations
from pathlib import Path
import argparse, gc, hashlib, json, math, time
import numpy as np
import pandas as pd
from PIL import Image
import torch, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
SEEDS=[42,1234,2025]
MODELS={
 'maxvit':{'name':'maxvit_base_tf_384.in21k_ft_in1k','size':384,'batch':8,'workers':4,'resize':424,'mean':(.5,.5,.5),'std':(.5,.5,.5)},
 'swinv2':{'name':'swinv2_base_window12to16_192to256.ms_in22k_ft_in1k','size':256,'batch':16,'workers':2,'resize':284,'mean':(.485,.456,.406),'std':(.229,.224,.225)},
}
CKPTS={
 'maxvit':{
  'direct':{42:'outputs_maxvit_base384_direct_s42_b8w4_v1',1234:'outputs_maxvit_base384_direct_s1234_b8w4_v1',2025:'outputs_maxvit_base384_direct_s2025_b8w4_v1'},
  'stage1':{42:'outputs_maxvit_stage1_s42_oneclick_v1',1234:'outputs_maxvit_stage1_s1234_oneclick_v2_1',2025:'outputs_maxvit_stage1_s2025_oneclick_v2_1'},
  'stage2':{42:'outputs_maxvit_stage2_s42_oneclick_v1',1234:'outputs_maxvit_stage2_s1234_oneclick_v2_1',2025:'outputs_maxvit_stage2_s2025_oneclick_v2_1'}},
 'swinv2':{
  'direct':{42:'outputs_swinv2_base_direct_s42_b16w2_v1',1234:'outputs_swinv2_base_direct_s1234_b16w2_v1',2025:'outputs_swinv2_base_direct_s2025_b16w2_v1'},
  'stage1':{42:'outputs_swinv2_stage1_s42_oneclick_v1',1234:'outputs_swinv2_stage1_s1234_oneclick_v2_1',2025:'outputs_swinv2_stage1_s2025_oneclick_v2_1'},
  'stage2':{42:'outputs_swinv2_stage2_s42_oneclick_v1',1234:'outputs_swinv2_stage2_s1234_oneclick_v2_1',2025:'outputs_swinv2_stage2_s2025_oneclick_v2_1'}}}
SUMMARY={'maxvit':'MAXVIT_3SEED_MEAN_PROBABILITY_VALIDATION_SUMMARY.json','swinv2':'SWINV2_3SEED_MEAN_PROBABILITY_VALIDATION_SUMMARY.json'}

class DS(Dataset):
 def __init__(self,df,tf): self.df=df.reset_index(drop=True); self.tf=tf
 def __len__(self): return len(self.df)
 def __getitem__(self,i): return self.tf(Image.open(self.df.iloc[i]['_path']).convert('RGB')),i

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()

def exact_threshold(y,p):
 y=np.asarray(y,int);p=np.asarray(p,float);ix=np.argsort(-p,kind='mergesort'); yy=y[ix];pp=p[ix]
 tp=np.cumsum(yy);fp=np.cumsum(1-yy);fn=y.sum()-tp;f=2*tp/np.maximum(1,2*tp+fp+fn);rec=tp/max(1,y.sum())
 ids=np.where(np.r_[pp[:-1]!=pp[1:],True])[0];j=sorted(ids,key=lambda i:(f[i],rec[i],-pp[i]),reverse=True)[0];return float(pp[j])

def ece(y,p,bins=15):
 edges=np.linspace(0,1,bins+1);v=0.0
 for i in range(bins):
  m=(p>=edges[i]) & ((p<edges[i+1]) if i<bins-1 else (p<=edges[i+1]))
  if m.any(): v+=m.mean()*abs(y[m].mean()-p[m].mean())
 return float(v)

def metrics(y,p,t):
 y=np.asarray(y,int);p=np.asarray(p,float);z=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,z,labels=[0,1]).ravel())
 return {'threshold':float(t),'n':len(y),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'auprc':float(average_precision_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])),'ece15':ece(y,p),'tn':tn,'fp':fp,'fn':fn,'tp':tp}

def load_state(ck):
 x=torch.load(ck,map_location='cpu',weights_only=False)
 for k in ['model','state_dict','model_state_dict']:
  if isinstance(x,dict) and k in x: return x[k],x
 return x,x

def infer(model_key,task,seed,df):
 cfg=MODELS[model_key]; tf=T.Compose([T.Resize(cfg['resize'],interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(cfg['size']),T.ToTensor(),T.Normalize(cfg['mean'],cfg['std'])])
 dl=DataLoader(DS(df,tf),batch_size=cfg['batch'],shuffle=False,num_workers=cfg['workers'],pin_memory=True,persistent_workers=cfg['workers']>0)
 ck=ROOT/CKPTS[model_key][task][seed]/'best_f1.pth'; state,payload=load_state(ck)
 model=timm.create_model(cfg['name'],pretrained=False,num_classes=1,drop_path_rate=.2).cuda().eval(); model.load_state_dict(state)
 p=np.empty(len(df),float)
 with torch.inference_mode():
  for x,i in dl:
   with torch.autocast('cuda',dtype=torch.bfloat16): z=model(x.cuda(non_blocking=True))
   p[i.numpy()]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
 del model;gc.collect();torch.cuda.empty_cache();return p,payload,ck

def checkpoint_threshold(payload):
 if isinstance(payload,dict):
  for obj in [payload.get('best'),payload]:
   if isinstance(obj,dict):
    for k in ['threshold','val_threshold','best_threshold']:
     if k in obj:return float(obj[k])
 raise KeyError('checkpoint threshold not found')

def lock_direct_ensemble_threshold(model_key):
 frames=[]
 for s in SEEDS:
  folder=ROOT/CKPTS[model_key]['direct'][s]
  candidates=[folder/'best_f1_validation_predictions.csv',folder/'best_f1_validation_predictions_with_metadata.csv']
  p=next((x for x in candidates if x.exists()),None)
  if p is None: raise FileNotFoundError(f'direct validation prediction missing: {folder}')
  d=pd.read_csv(p); pc=next(c for c in ['probability','y_prob','prob'] if c in d); yc=next(c for c in ['y_true','direct_target_geq2'] if c in d)
  key='manifest_row' if 'manifest_row' in d else ('image_path' if 'image_path' in d else None)
  if key is None: d['_key']=np.arange(len(d));key='_key'
  frames.append(d[[key,yc,pc]].rename(columns={yc:'y',pc:f'p{s}'}))
 m=frames[0]
 for x in frames[1:]:m=m.merge(x,on=[key,'y'],validate='one_to_one')
 return exact_threshold(m.y.to_numpy(),m[[f'p{s}' for s in SEEDS]].mean(axis=1).to_numpy())

def patient_metrics(df,p,t):
 q=pd.DataFrame({'pid':df.patient_id.astype(str),'y':df.direct_target_geq2.astype(int),'p':p}).groupby('pid',as_index=False).agg(y=('y','max'),p=('p','max'))
 return metrics(q.y.to_numpy(),q.p.to_numpy(),t)

def run(split):
 if split not in ['internal_test','external_holdout']:raise ValueError(split)
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 d=pd.read_csv(MANIFEST); d=d[d.split.astype(str).str.lower().eq(split)].copy().reset_index(drop=True)
 d['_path']=d.image_path.astype(str)
 
 missing_mask = ~d['_path'].map(lambda x: Path(x).exists())
 if missing_mask.any():
  missing=d.loc[missing_mask,['image','image_path']].copy()
  missing.to_csv(ROOT/f'MISSING_IMAGES_{split}.csv',index=False)
  raise FileNotFoundError(f'{int(missing_mask.sum())} images missing; see MISSING_IMAGES_{split}.csv')
 out=ROOT/f'evaluation_locked_{split}_20261024';out.mkdir(exist_ok=True)
 audit={'split':split,'manifest':str(MANIFEST),'manifest_sha256':sha256(MANIFEST),'n':len(d),'patients':int(d.patient_id.nunique()),'positive':int(d.direct_target_geq2.sum()),'models':{}}
 all_metrics=[]
 for mk in ['maxvit','swinv2']:
  summary=json.loads((ROOT/SUMMARY[mk]).read_text());t1=float(summary['stage1_ensemble']['threshold']);t2=float(summary['stage2_ensemble_oracle_subset']['threshold']);tsoft=float(summary['mean_of_seed_soft_products']['threshold']);td=lock_direct_ensemble_threshold(mk)
  prob={task:{} for task in ['direct','stage1','stage2']}; indiv_thr={}
  for task in prob:
   for s in SEEDS:
    prob[task][s],payload,ck=infer(mk,task,s,d); indiv_thr[(task,s)]=checkpoint_threshold(payload);audit['models'].setdefault(mk,{}).setdefault('checkpoints',{})[f'{task}_{s}']={'path':str(ck),'sha256':sha256(ck),'threshold':indiv_thr[(task,s)]}
  pdirect=np.mean([prob['direct'][s] for s in SEEDS],axis=0);p1=np.mean([prob['stage1'][s] for s in SEEDS],axis=0);p2=np.mean([prob['stage2'][s] for s in SEEDS],axis=0);psoft=np.mean([prob['stage1'][s]*prob['stage2'][s] for s in SEEDS],axis=0)
  hard=((p1>=t1)&(p2>=t2)).astype(float)
  pred=d[['image','image_path','patient_id','eye','dr_grade','direct_target_geq2','stage1_target_geq1','stage2_eligible','stage2_target_geq2']].copy()
  for task in prob:
   for s in SEEDS:pred[f'p_{task}_s{s}']=prob[task][s]
  pred['p_direct_mean3']=pdirect;pred['p_stage1_mean3']=p1;pred['p_stage2_mean3']=p2;pred['p_soft_mean_products']=psoft;pred['pred_hard_mean3']=hard.astype(int)
  pred.to_csv(out/f'{mk.upper()}_{split}_LOCKED_PREDICTIONS.csv',index=False,float_format='%.17g')
  entries=[('direct_mean3',d.direct_target_geq2.to_numpy(),pdirect,td),('stage1_mean3',d.stage1_target_geq1.to_numpy(),p1,t1),('hard_mean3',d.direct_target_geq2.to_numpy(),hard,.5),('soft_mean_products',d.direct_target_geq2.to_numpy(),psoft,tsoft)]
  elig=d.stage2_eligible.astype(bool).to_numpy();entries.append(('stage2_oracle_mean3',d.stage2_target_geq2.to_numpy()[elig],p2[elig],t2))
  model_metrics={}
  for name,y,p,t in entries:
   m=metrics(y,p,t);m.update({'model':mk,'method':name,'split':split});all_metrics.append(m);model_metrics[name]=m
  model_metrics['patient_direct_mean3']=patient_metrics(d,pdirect,td);model_metrics['patient_soft_mean_products']=patient_metrics(d,psoft,tsoft)
  for s in SEEDS:
   m=metrics(d.direct_target_geq2.to_numpy(),prob['direct'][s],indiv_thr[('direct',s)]);m.update({'model':mk,'method':f'direct_s{s}','split':split});all_metrics.append(m)
  audit['models'][mk]['locked_thresholds']={'direct_mean3':td,'stage1_mean3':t1,'stage2_mean3':t2,'soft_mean_products':tsoft};audit['models'][mk]['metrics']=model_metrics
 pd.DataFrame(all_metrics).to_csv(out/f'LOCKED_{split}_METRICS.csv',index=False)
 (out/'EVALUATION_AUDIT_AND_RESULTS.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 (out/'RUN_COMPLETE.json').write_text(json.dumps({'decision':'PASS','split':split,'output':str(out),'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2))
 print(json.dumps({'PASS':True,'split':split,'output':str(out)},indent=2))

if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();ap=argparse.ArgumentParser();ap.add_argument('--split',required=True,choices=['internal_test','external_holdout']);run(ap.parse_args().split)
