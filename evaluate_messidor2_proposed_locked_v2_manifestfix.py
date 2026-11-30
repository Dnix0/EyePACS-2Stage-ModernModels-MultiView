from __future__ import annotations
from pathlib import Path
import gc, hashlib, json, os, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss, log_loss
import run_swinv2_mv_equalmean_twostage_multiseed_locked as mv_runner

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'MESSIDOR2_EXTERNAL_MANIFEST_STEM_ALIGNED.csv'
MAXP=ROOT/'evaluation_external_messidor2_20261024'/'MAXVIT_MESSIDOR2_PREDICTIONS.csv'
if not MAXP.exists(): MAXP=ROOT/'MAXVIT_MESSIDOR2_PREDICTIONS.csv'
CACHE=Path(r'D:\EyePACS_CACHE\external\messidor2_mv_native_clahe_cache_v1')
LOCK=ROOT/'locked_proposed_equal_50_50_validation_v1'/'PROPOSED_EQUAL_50_50_VALIDATION_LOCK.json'
OUT=ROOT/'evaluation_external_messidor2_proposed_locked_v1'
SEEDS=[42,1234,2025]; BATCH=4; WORKERS=4
DIRS={
 'stage1':{42:'outputs_swinv2_mv_equalmean_twostage_s42_v1_stage1_b4w4a4_batched',1234:'outputs_swinv2_mv_equalmean_twostage_s1234_v1_stage1_b4w4a4_batched',2025:'outputs_swinv2_mv_equalmean_twostage_s2025_v1_stage1_b4w4a4_batched'},
 'stage2':{42:'outputs_swinv2_mv_equalmean_twostage_s42_v1_stage2_b4w4a4_batched',1234:'outputs_swinv2_mv_equalmean_twostage_s1234_v1_stage2_b4w4a4_batched',2025:'outputs_swinv2_mv_equalmean_twostage_s2025_v1_stage2_b4w4a4_batched'}}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def ece(y,p,bins=15):
 e=np.linspace(0,1,bins+1);v=0.
 for i in range(bins):
  m=(p>=e[i])&((p<e[i+1]) if i<bins-1 else (p<=e[i+1]))
  if m.any():v+=m.mean()*abs(y[m].mean()-p[m].mean())
 return float(v)
def met(y,p,t,binary=False):
 z=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,z,labels=[0,1]).ravel())
 d={'threshold':float(t),'n':len(y),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'tn':tn,'fp':fp,'fn':fn,'tp':tp}
 if not binary:d.update(auroc=float(roc_auc_score(y,p)),auprc=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),nll=float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])),ece15=ece(y,p))
 else:d.update(auroc=None,auprc=None,brier=None,nll=None,ece15=None)
 return d
def enrich(m,d,p,t,binary=False):
 z=(p>=t).astype(int)
 for g in range(5):
  q=d.dr_grade.eq(g).to_numpy();m[f'grade{g}_n']=int(q.sum());m[f'grade{g}_positive_rate']=float(z[q].mean()) if q.any() else None
 q=pd.DataFrame({'pid':d.patient_id_external.astype(str),'y':d.direct_target_geq2.astype(int),'p':p}).groupby('pid').agg(y=('y','max'),p=('p','max'))
 pm=met(q.y.to_numpy(),q.p.to_numpy(),t,binary=binary);m['patient_n']=len(q);m['patient_recall']=pm['recall'];m['patient_specificity']=pm['specificity'];m['patient_f1']=pm['f1'];m['patient_fn']=pm['fn'];m['patient_fp']=pm['fp']
 return m
def cp_path(key):return OUT/'intermediate'/f'{key}.npz'
def load_cache(path,images,cksha):
 if not path.exists():return None
 z=np.load(path,allow_pickle=False)
 if str(z['checkpoint_sha256'])!=cksha:return None
 if not np.array_equal(z['image_id'].astype(str),np.asarray(images,str)):return None
 p=z['probability'].astype(float)
 return p if len(p)==len(images) and np.isfinite(p).all() else None
def save_cache(path,p,images,cksha):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.npz.tmp')
 with open(tmp,'wb') as f:np.savez_compressed(f,probability=p,image_id=np.asarray(images,str),checkpoint_sha256=np.asarray(cksha))
 tmp.replace(path)
def infer(task,seed,d):
 ck=ROOT/DIRS[task][seed]/'best_f1.pth';cksha=sha(ck);key=f'mv_{task}_{seed}';cp=cp_path(key);cached=load_cache(cp,d.image_id.astype(str),cksha)
 if cached is not None:print(f'[CACHE] {key}: reused',flush=True);return cached,ck,cksha,'reused'
 payload=torch.load(ck,map_location='cpu',weights_only=False);model=mv_runner.SwinMVEqualMean('batched').cuda().eval();model.load_state_dict(payload['model'])
 ds=mv_runner.MultiViewDataset(d,False,task,CACHE);dl=DataLoader(ds,batch_size=BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2)
 p=np.empty(len(d),float)
 with torch.inference_mode():
  for x,_y,idx in dl:
   with torch.autocast('cuda',dtype=torch.bfloat16):z,_=model(x.cuda(non_blocking=True))
   p[idx.numpy()]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
 save_cache(cp,p,d.image_id.astype(str),cksha);del model;gc.collect();torch.cuda.empty_cache();print(f'[CACHE] {key}: computed',flush=True);return p,ck,cksha,'computed'
def main():
 if os.name=='nt' and CACHE.drive.upper()!='D:':raise RuntimeError('Cache must be on D drive')
 if len(list(CACHE.glob('*.png')))!=1744:raise RuntimeError('Messidor cache must contain 1744 PNGs')
 lock=json.loads(LOCK.read_text(encoding='utf-8'));t1=float(lock['thresholds']['stage1']);t2=float(lock['thresholds']['stage2']);ts=float(lock['thresholds']['soft_product'])
 d=pd.read_csv(MANIFEST)
 if 'dr_grade' not in d.columns and 'adjudicated_dr_grade' in d.columns:
  d=d.rename(columns={'adjudicated_dr_grade':'dr_grade'})
 required={'image_id','image_path','patient_id_external','dr_grade','direct_target_geq2','stage1_target_geq1','stage2_eligible','stage2_target_geq2','primary_eligible'}
 missing=required-set(d.columns)
 if missing: raise KeyError(f'Manifest columns missing: {sorted(missing)}')
 d=d[d.primary_eligible.astype(str).str.lower().isin(['true','1'])].copy().reset_index(drop=True)
 if len(d)!=1744 or d.patient_id_external.nunique()!=874 or int(d.direct_target_geq2.sum())!=457:raise RuntimeError('Manifest audit failed')
 d['image']=d.image_id.astype(str);d['original_image_path']=d.image_path.astype(str)
 mx=pd.read_csv(MAXP);key='image_id' if 'image_id' in mx.columns else 'image';mx[key]=mx[key].astype(str);d.image_id=d.image_id.astype(str)
 mcols=[c for c in ['p_stage1_mean3','p_stage2_mean3'] if c in mx]
 if len(mcols)!=2:raise KeyError(f'MaxViT columns missing, found {mcols}')
 aligned=d.merge(mx[[key]+mcols],left_on='image_id',right_on=key,how='left',validate='one_to_one')
 if aligned[mcols].isna().any().any():raise RuntimeError('MaxViT alignment missing probabilities')
 # dataset columns after merge
 if key!='image_id' and key in aligned:aligned=aligned.drop(columns=[key])
 probs={};audit_cp={};cache_status={}
 for task in ['stage1','stage2']:
  for s in SEEDS:
   p,ck,cksha,status=infer(task,s,d);probs[f'{task}_{s}']=p;audit_cp[f'swinv2_mv_{task}_{s}']={'path':str(ck),'sha256':cksha};cache_status[f'{task}_{s}']=status
 mv1=np.mean([probs[f'stage1_{s}'] for s in SEEDS],axis=0);mv2=np.mean([probs[f'stage2_{s}'] for s in SEEDS],axis=0)
 mx1=aligned.p_stage1_mean3.to_numpy(float);mx2=aligned.p_stage2_mean3.to_numpy(float);p1=.5*mx1+.5*mv1;p2=.5*mx2+.5*mv2;soft=p1*p2;hard=((p1>=t1)&(p2>=t2)).astype(int);sp=(soft>=ts).astype(int);y=d.direct_target_geq2.astype(int).to_numpy()
 hm=enrich(met(y,hard.astype(float),.5,binary=True),d,hard.astype(float),.5,binary=True);sm=enrich(met(y,soft,ts),d,soft,ts)
 out=d.copy()
 for k,v in probs.items():out['p_mv_'+k]=v
 out['p_maxvit_stage1_mean3']=mx1;out['p_maxvit_stage2_mean3']=mx2;out['p_swinv2_mv_stage1_mean3']=mv1;out['p_swinv2_mv_stage2_mean3']=mv2;out['p_proposed_stage1']=p1;out['p_proposed_stage2']=p2;out['p_proposed_soft']=soft;out['pred_proposed_hard']=hard;out['pred_proposed_soft']=sp
 OUT.mkdir(exist_ok=True);out.to_csv(OUT/'PROPOSED_EQUAL_50_50_MESSIDOR2_LOCKED_PREDICTIONS.csv',index=False,float_format='%.17g');pd.DataFrame([{'method':'Hard Cascade',**hm},{'method':'Soft Product',**sm}]).to_csv(OUT/'PROPOSED_EQUAL_50_50_MESSIDOR2_LOCKED_METRICS.csv',index=False)
 audit={'decision':'PASS','dataset':'Messidor-2','n':len(d),'patients':int(d.patient_id_external.nunique()),'positive':int(y.sum()),'weights':{'maxvit_sv':.5,'swinv2_mv':.5},'thresholds':{'stage1':t1,'stage2':t2,'soft':ts},'batch_workers':{'maxvit_sv':[8,4],'swinv2_mv':[4,4]},'manifest_sha256':sha(MANIFEST),'maxvit_predictions_sha256':sha(MAXP),'lock_sha256':sha(LOCK),'cache_root':str(CACHE),'checkpoints':audit_cp,'prediction_cache':cache_status,'metrics':{'hard':hm,'soft':sm},'external_label_selection':False}
 (OUT/'EVALUATION_AUDIT_AND_RESULTS.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');(OUT/'RUN_COMPLETE.json').write_text(json.dumps({'decision':'PASS','completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'output':str(OUT)},indent=2),encoding='utf-8')
 print(json.dumps({'PASS':True,'output':str(OUT),'hard':hm,'soft':sm},indent=2))
if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();main()
