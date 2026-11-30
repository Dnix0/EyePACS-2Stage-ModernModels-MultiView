from __future__ import annotations
from pathlib import Path
import argparse, gc, json, random, subprocess, sys, time, traceback
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import timm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_mambaout_batch_workers_v1';OUT.mkdir(exist_ok=True)
MODEL='mambaout_base_plus_rw.sw_e150_r384_in12k_ft_in1k'
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
CANDIDATES=[(8,2),(8,4),(12,2),(12,4),(16,2),(16,4),(20,2),(20,4)]
SEED=42;WARMUP=3;MEASURE=10;VRAM_LIMIT_GB=14.5

class TrainDataset(Dataset):
 def __init__(self,df,tf):self.df=df.reset_index(drop=True);self.tf=tf
 def __len__(self):return len(self.df)
 def __getitem__(self,i):
  r=self.df.iloc[i];return self.tf(Image.open(r['_path']).convert('RGB')),torch.tensor([float(r['_y'])])

def pick(df,names):
 for c in names:
  if c in df:return c
 raise KeyError(names)
def worker_init(w):
 s=SEED+w;random.seed(s);np.random.seed(s);torch.manual_seed(s)
def finite_grads(model):
 n=0
 for p in model.parameters():
  if p.grad is not None:
   n+=1
   if not torch.isfinite(p.grad).all():return False,n
 return n>0,n

def child(batch,workers):
 result={'batch_size':batch,'workers':workers,'status':'ERROR'}
 try:
  random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
  m=pd.read_csv(MANIFEST);split=pick(m,['split','data_split']);path=pick(m,['image_path','cached_path','path']);label=pick(m,['direct_target_geq2','label_geq2','target_geq2','y_true'])
  d=m[m[split].astype(str).str.lower().eq('train')].copy();d['_path']=d[path].astype(str);d['_y']=d[label].astype(int)
  tf=T.Compose([T.RandomResizedCrop(384,scale=(.8,1.0),ratio=(.9,1.1),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.RandAugment(num_ops=2,magnitude=9),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225)),T.RandomErasing(p=.25)])
  g=torch.Generator().manual_seed(SEED)
  kw=dict(batch_size=batch,shuffle=True,num_workers=workers,pin_memory=True,drop_last=True,worker_init_fn=worker_init,generator=g)
  if workers>0:kw.update(persistent_workers=True,prefetch_factor=2)
  loader=DataLoader(TrainDataset(d,tf),**kw);it=iter(loader)
  model=timm.create_model(MODEL,pretrained=True,num_classes=1,drop_path_rate=.2).cuda().train();opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.05);crit=torch.nn.BCEWithLogitsLoss()
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();times=[];loss_last=None;grad_ok=True
  for step in range(WARMUP+MEASURE):
   try:x,y=next(it)
   except StopIteration:it=iter(loader);x,y=next(it)
   torch.cuda.synchronize();t0=time.perf_counter();opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x.cuda(non_blocking=True));loss=crit(z.float(),y.cuda(non_blocking=True))
   loss.backward();grad_ok,_=finite_grads(model);opt.step();torch.cuda.synchronize();dt=time.perf_counter()-t0
   if step>=WARMUP:times.append(dt)
   loss_last=float(loss.detach().cpu())
  mean=float(np.mean(times));median=float(np.median(times))
  result.update(status='PASS',train_n=len(d),step_sec_mean=mean,step_sec_median=median,images_per_sec=batch/mean,peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,loss_last=loss_last,loss_finite=np.isfinite(loss_last).item(),gradients_finite=bool(grad_ok))
 except torch.cuda.OutOfMemoryError as e:
  result.update(status='OOM',error=repr(e))
 except Exception as e:
  result.update(error=repr(e),traceback=traceback.format_exc())
 print(json.dumps(result,ensure_ascii=False))

def main():
 rep={'protocol':'MAMBAOUT_BATCH_WORKERS_AUDIT_V1','model':MODEL,'input_size':384,'precision':'BF16','candidates':[list(x) for x in CANDIDATES],'train_access':True,'validation_access':False,'internal_access':False,'external_access':False,'results':[],'decision':'FAIL'}
 for b,w in CANDIDATES:
  cmd=[sys.executable,str(Path(__file__).resolve()),'--child','--batch',str(b),'--workers',str(w)]
  p=subprocess.run(cmd,capture_output=True,text=True)
  lines=[x for x in p.stdout.splitlines() if x.strip().startswith('{')]
  try:r=json.loads(lines[-1])
  except Exception:r={'batch_size':b,'workers':w,'status':'ERROR','stdout':p.stdout,'stderr':p.stderr,'returncode':p.returncode}
  rep['results'].append(r);print(json.dumps(r,ensure_ascii=False))
 valid=[r for r in rep['results'] if r.get('status')=='PASS' and r.get('loss_finite') and r.get('gradients_finite') and r.get('peak_reserved_gb',99)<=VRAM_LIMIT_GB]
 if valid:
  best=max(valid,key=lambda r:r['images_per_sec']);rep['recommendation']={'batch_size':best['batch_size'],'workers':best['workers'],'images_per_sec':best['images_per_sec'],'peak_reserved_gb':best['peak_reserved_gb'],'selection_rule':f'highest throughput among finite candidates with reserved VRAM <= {VRAM_LIMIT_GB} GB'};rep['decision']='PASS_TO_MAMBAOUT_DIRECT_S42_BUILD'
 else:rep['blockers']=['no_safe_successful_candidate']
 (OUT/'MAMBAOUT_BATCH_WORKERS_AUDIT.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(rep,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)

if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();ap=argparse.ArgumentParser();ap.add_argument('--child',action='store_true');ap.add_argument('--batch',type=int);ap.add_argument('--workers',type=int);a=ap.parse_args();child(a.batch,a.workers) if a.child else main()
