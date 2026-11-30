from __future__ import annotations
from pathlib import Path
import argparse, gc, hashlib, json, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss, log_loss

import evaluate_maxvit_swinv2_locked_v2 as sv
import run_swinv2_mv_equalmean_twostage_multiseed_locked as mv

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
LOCK=ROOT/'locked_proposed_equal_50_50_validation_v1'/'PROPOSED_EQUAL_50_50_VALIDATION_LOCK.json'
CACHE=Path(r'D:\EyePACS_CACHE\mv_native_clahe_cache_v1')
SEEDS=[42,1234,2025]
MV_DIRS={
 'stage1':{42:'outputs_swinv2_mv_equalmean_twostage_s42_v1_stage1_b4w4a4_batched',1234:'outputs_swinv2_mv_equalmean_twostage_s1234_v1_stage1_b4w4a4_batched',2025:'outputs_swinv2_mv_equalmean_twostage_s2025_v1_stage1_b4w4a4_batched'},
 'stage2':{42:'outputs_swinv2_mv_equalmean_twostage_s42_v1_stage2_b4w4a4_batched',1234:'outputs_swinv2_mv_equalmean_twostage_s1234_v1_stage2_b4w4a4_batched',2025:'outputs_swinv2_mv_equalmean_twostage_s2025_v1_stage2_b4w4a4_batched'}}
BATCH=4; WORKERS=0

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def ece(y,p,bins=15):
 edges=np.linspace(0,1,bins+1);v=0.0
 for i in range(bins):
  q=(p>=edges[i]) & ((p<edges[i+1]) if i<bins-1 else (p<=edges[i+1]))
  if q.any():v+=q.mean()*abs(y[q].mean()-p[q].mean())
 return float(v)

def metrics(y,p,t):
 y=np.asarray(y,int);p=np.asarray(p,float);z=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,z,labels=[0,1]).ravel())
 return {'threshold':float(t),'n':len(y),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'auprc':float(average_precision_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])),'ece15':ece(y,p),'tn':tn,'fp':fp,'fn':fn,'tp':tp}

def patient_metrics(d,p,t):
 q=pd.DataFrame({'pid':d.patient_id.astype(str),'y':d.direct_target_geq2.astype(int),'p':p}).groupby('pid',as_index=False).agg(y=('y','max'),p=('p','max'))
 return metrics(q.y.to_numpy(),q.p.to_numpy(),t)

def prediction_cache_path(out, key):
 return out/'intermediate'/f'{key}.npz'

def save_prediction_cache(path, p, images, checkpoint_sha, split):
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.npz.tmp')
 with open(tmp,'wb') as f:
  np.savez_compressed(f,probability=np.asarray(p,float),image=np.asarray(images,str),checkpoint_sha256=np.asarray(checkpoint_sha),split=np.asarray(split))
 tmp.replace(path)

def load_prediction_cache(path, images, checkpoint_sha, split):
 if not path.exists(): return None
 z=np.load(path,allow_pickle=False)
 if str(z['checkpoint_sha256'])!=checkpoint_sha or str(z['split'])!=split: return None
 if not np.array_equal(z['image'].astype(str),np.asarray(images,str)): return None
 p=z['probability'].astype(float)
 if len(p)!=len(images) or not np.isfinite(p).all(): return None
 return p

def infer_mv(task,seed,d):
 ck=ROOT/MV_DIRS[task][seed]/'best_f1.pth'
 payload=torch.load(ck,map_location='cpu',weights_only=False)
 model=mv.SwinMVEqualMean('batched').cuda().eval(); model.load_state_dict(payload['model'])
 ds=mv.MultiViewDataset(d,False,task,CACHE)
 dl=DataLoader(ds,batch_size=BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,persistent_workers=False)
 p=np.empty(len(d),float)
 with torch.inference_mode():
  for x,_y,idx in dl:
   with torch.autocast('cuda',dtype=torch.bfloat16):z,_=model(x.cuda(non_blocking=True))
   p[idx.numpy()]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
 del model;gc.collect();torch.cuda.empty_cache()
 return p,ck,payload

def run(split):
 if split not in ['internal_test','external_holdout']:raise ValueError(split)
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 if CACHE.drive.upper()!='D:':raise RuntimeError(f'CACHE_ROOT must be D drive: {CACHE}')
 if not CACHE.is_dir():raise FileNotFoundError(CACHE)
 if len(list(CACHE.glob('*.png')))!=35126:raise RuntimeError('Protected cache PNG count must be 35126')
 lock=json.loads(LOCK.read_text(encoding='utf-8'))
 if lock['decision']!='LOCKED_FOR_PROTECTED_EVALUATION':raise RuntimeError('Invalid lock decision')
 t1=float(lock['thresholds']['stage1']);t2=float(lock['thresholds']['stage2']);ts=float(lock['thresholds']['soft_product'])
 d=pd.read_csv(MANIFEST);d=d[d.split.astype(str).str.lower().eq(split)].copy().reset_index(drop=True);d['_path']=d.image_path.astype(str)
 if len(d)!=3514 or d.patient_id.nunique()!=1757:raise RuntimeError(f'Unexpected protected split size: {len(d)}, {d.patient_id.nunique()}')
 miss=~d._path.map(lambda x:Path(x).exists())
 if miss.any():raise FileNotFoundError(f'{int(miss.sum())} global images missing')
 out=ROOT/f'evaluation_proposed_equal_50_50_locked_{split}_v1';out.mkdir(exist_ok=True)
 audit={'decision':'PASS','resume_enabled':True,'split':split,'lock':str(LOCK),'lock_sha256':sha256(LOCK),'manifest_sha256':sha256(MANIFEST),'cache_root':str(CACHE),'cache_png_count':35126,'n':len(d),'patients':int(d.patient_id.nunique()),'positive':int(d.direct_target_geq2.sum()),'weights':{'maxvit_sv':0.5,'swinv2_mv':0.5},'thresholds':{'stage1':t1,'stage2':t2,'soft':ts},'checkpoints':{}}
 prob={}
 images=d.image.astype(str).to_numpy()
 audit['prediction_cache']={}
 # MaxViT single-view, three seeds, Stage 1 and full-split Stage 2
 for task in ['stage1','stage2']:
  for s in SEEDS:
   key=f'maxvit_{task}_{s}'; ck=ROOT/sv.CKPTS['maxvit'][task][s]/'best_f1.pth'; cksha=sha256(ck); cp=prediction_cache_path(out,key)
   cached=load_prediction_cache(cp,images,cksha,split)
   if cached is None:
    prob[key],payload,ck2=sv.infer('maxvit',task,s,d); save_prediction_cache(cp,prob[key],images,cksha,split); status='computed'
   else: prob[key]=cached; status='reused'
   audit['checkpoints'][key]={'path':str(ck),'sha256':cksha}; audit['prediction_cache'][key]={'path':str(cp),'status':status}
   print(f'[CACHE] {key}: {status}',flush=True)
 # SwinV2 multi-view, three seeds, Stage 1 and full-split Stage 2
 for task in ['stage1','stage2']:
  for s in SEEDS:
   key=f'mv_{task}_{s}'; ck=ROOT/MV_DIRS[task][s]/'best_f1.pth'; cksha=sha256(ck); cp=prediction_cache_path(out,key)
   cached=load_prediction_cache(cp,images,cksha,split)
   if cached is None:
    prob[key],ck2,payload=infer_mv(task,s,d); save_prediction_cache(cp,prob[key],images,cksha,split); status='computed'
   else: prob[key]=cached; status='reused'
   audit['checkpoints'][f'swinv2_mv_{task}_{s}']={'path':str(ck),'sha256':cksha}; audit['prediction_cache'][key]={'path':str(cp),'status':status}
   print(f'[CACHE] {key}: {status}',flush=True)
 mx1=np.mean([prob[f'maxvit_stage1_{s}'] for s in SEEDS],axis=0);mx2=np.mean([prob[f'maxvit_stage2_{s}'] for s in SEEDS],axis=0)
 mv1=np.mean([prob[f'mv_stage1_{s}'] for s in SEEDS],axis=0);mv2=np.mean([prob[f'mv_stage2_{s}'] for s in SEEDS],axis=0)
 p1=.5*mx1+.5*mv1;p2=.5*mx2+.5*mv2;soft=p1*p2;hard=((p1>=t1)&(p2>=t2)).astype(int);softpred=(soft>=ts).astype(int)
 y=d.direct_target_geq2.astype(int).to_numpy()
 hm=metrics(y,hard.astype(float),.5);hm['auroc']=None;hm['auprc']=None;hm['brier']=None;hm['nll']=None;hm['ece15']=None
 sm=metrics(y,soft,ts)
 for name,m,pred in [('hard',hm,hard),('soft',sm,softpred)]:
  for g in range(5):
   q=d.dr_grade.eq(g).to_numpy();m[f'grade{g}_n']=int(q.sum());m[f'grade{g}_positive_rate']=float(pred[q].mean())
  pm=patient_metrics(d,hard.astype(float) if name=='hard' else soft,.5 if name=='hard' else ts);m['patient_recall']=pm['recall'];m['patient_fn']=pm['fn'];m['patient_n']=pm['n']
 pred=d[['image','image_path','patient_id','eye','dr_grade','direct_target_geq2','stage1_target_geq1','stage2_eligible','stage2_target_geq2']].copy()
 for k,v in prob.items():pred['p_'+k]=v
 pred['p_maxvit_stage1_mean3']=mx1;pred['p_maxvit_stage2_mean3']=mx2;pred['p_swinv2_mv_stage1_mean3']=mv1;pred['p_swinv2_mv_stage2_mean3']=mv2;pred['p_proposed_stage1']=p1;pred['p_proposed_stage2']=p2;pred['p_proposed_soft']=soft;pred['pred_proposed_hard']=hard;pred['pred_proposed_soft']=softpred
 pred.to_csv(out/f'PROPOSED_EQUAL_50_50_{split.upper()}_LOCKED_PREDICTIONS.csv',index=False,float_format='%.17g')
 pd.DataFrame([{'method':'Hard Cascade',**hm},{'method':'Soft Product',**sm}]).to_csv(out/f'PROPOSED_EQUAL_50_50_{split.upper()}_LOCKED_METRICS.csv',index=False)
 audit['metrics']={'hard':hm,'soft':sm};(out/'EVALUATION_AUDIT_AND_RESULTS.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');(out/'RUN_COMPLETE.json').write_text(json.dumps({'decision':'PASS','split':split,'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'output':str(out)},indent=2),encoding='utf-8')
 print(json.dumps({'PASS':True,'split':split,'output':str(out),'hard':hm,'soft':sm},indent=2))

if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();ap=argparse.ArgumentParser();ap.add_argument('--split',required=True,choices=['internal_test','external_holdout']);run(ap.parse_args().split)
