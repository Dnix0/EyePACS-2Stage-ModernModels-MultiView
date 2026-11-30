from __future__ import annotations
import argparse, gc, json, os, random, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_convnext_joint_batch_workers_v1'
OUT.mkdir(exist_ok=True)
RUNNER=ROOT/'run_convnext_joint_cumulative_ordinal_s42_v1.py'
if not RUNNER.exists(): raise FileNotFoundError(RUNNER)
import importlib.util
spec=importlib.util.spec_from_file_location('joint_runner',RUNNER); R=importlib.util.module_from_spec(spec); spec.loader.exec_module(R)

BATCHES=[4,8,12,16]
WORKERS=[0,2,4,8]
WARMUP_STEPS=5
MEASURE_STEPS=30
LOADER_BATCHES=80
MEMORY_HEADROOM=0.90

def cleanup():
 gc.collect()
 if torch.cuda.is_available(): torch.cuda.empty_cache(); torch.cuda.synchronize()

def gpu_info():
 p=torch.cuda.get_device_properties(0)
 return {'name':p.name,'total_vram_gb':p.total_memory/2**30,'cuda':torch.version.cuda,'torch':torch.__version__}

def batch_benchmark(batch):
 cleanup(); device=torch.device('cuda'); result={'batch_size':batch,'status':'FAIL'}
 try:
  model=R.JointOrdinal().to(device); model.train(); opt=torch.optim.AdamW(model.parameters(),lr=1e-6)
  x=torch.randn(batch,3,384,384,device=device); y=torch.zeros(batch,2,device=device); y[:,0]=1; y[::2,1]=1
  torch.cuda.reset_peak_memory_stats(); times=[]
  for step in range(WARMUP_STEPS+MEASURE_STEPS):
   torch.cuda.synchronize(); t=time.perf_counter(); opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16): loss=F.binary_cross_entropy_with_logits(model(x),y)
   loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step(); torch.cuda.synchronize(); dt=time.perf_counter()-t
   if step>=WARMUP_STEPS: times.append(dt)
  peak=torch.cuda.max_memory_allocated()/2**30; reserved=torch.cuda.max_memory_reserved()/2**30; total=torch.cuda.get_device_properties(0).total_memory/2**30
  result.update(status='PASS',step_sec_median=float(np.median(times)),step_sec_mean=float(np.mean(times)),images_per_sec=float(batch/np.mean(times)),peak_allocated_gb=peak,peak_reserved_gb=reserved,vram_fraction=peak/total,headroom_pass=bool(peak/total<=MEMORY_HEADROOM),last_loss=float(loss.item()))
 except torch.cuda.OutOfMemoryError as e:
  result.update(status='OOM',error=str(e))
 except Exception as e:
  result.update(status='ERROR',error=repr(e),traceback=traceback.format_exc())
 finally:
  try: del model,opt,x,y
  except: pass
  cleanup()
 return result

def loader_benchmark(train_df,batch,workers):
 result={'batch_size':batch,'workers':workers,'status':'FAIL'}
 try:
  ds=R.FundusDataset(train_df,True); kwargs=dict(batch_size=batch,shuffle=True,num_workers=workers,pin_memory=True,worker_init_fn=R.worker_init,generator=torch.Generator().manual_seed(R.SEED),persistent_workers=workers>0)
  loader=DataLoader(ds,**kwargs); it=iter(loader); times=[]; n=0
  # include initial startup separately
  t0=time.perf_counter(); first=next(it); startup=time.perf_counter()-t0; n+=len(first[0])
  for _ in range(LOADER_BATCHES-1):
   t=time.perf_counter()
   try: b=next(it)
   except StopIteration: break
   times.append(time.perf_counter()-t); n+=len(b[0])
  elapsed=startup+sum(times)
  result.update(status='PASS',startup_sec=startup,steady_batch_sec_median=float(np.median(times)) if times else None,images_per_sec=float(n/elapsed),images=n,batches=1+len(times))
 except Exception as e: result.update(status='ERROR',error=repr(e),traceback=traceback.format_exc())
 return result

def main():
 if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
 R.seed_all(R.SEED)
 df=pd.read_csv(R.MANIFEST); split_col=R.find_col(df,['split','patient_split','set']); train_df=df[df[split_col].astype(str).str.lower().isin(['train','training'])].copy()
 gpu=gpu_info(); batch_results=[batch_benchmark(b) for b in BATCHES]
 feasible=[x for x in batch_results if x['status']=='PASS' and x['headroom_pass']]
 if not feasible: feasible=[x for x in batch_results if x['status']=='PASS']
 if not feasible: raise RuntimeError('No feasible batch')
 # Worker audit at the largest safe batch and at B4 baseline.
 audit_batches=sorted(set([4,max(x['batch_size'] for x in feasible)]))
 worker_results=[loader_benchmark(train_df,b,w) for b in audit_batches for w in WORKERS]
 # Systems recommendation. Final research choice still requires a full Seed42 one-change run.
 safe=max(feasible,key=lambda x:(x['images_per_sec'],x['batch_size']))
 wr=[x for x in worker_results if x['batch_size']==safe['batch_size'] and x['status']=='PASS']
 bestw=max(wr,key=lambda x:x['images_per_sec']) if wr else None
 recommendation={'candidate_batch':safe['batch_size'],'candidate_workers':bestw['workers'] if bestw else 4,'rule':'highest measured GPU throughput among <=90% VRAM candidates; then highest loader throughput','requires_full_seed42_validation':True,'do_not_change_lr':True}
 out={'protocol':'CONVNEXT_JOINT_BATCH_WORKERS_SYSTEM_AUDIT_V1','gpu':gpu,'batch_candidates':BATCHES,'worker_candidates':WORKERS,'steps':{'warmup':WARMUP_STEPS,'measure':MEASURE_STEPS,'loader_batches':LOADER_BATCHES},'batch_results':batch_results,'worker_results':worker_results,'recommendation':recommendation}
 (OUT/'batch_workers_audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
 pd.DataFrame(batch_results).to_csv(OUT/'batch_benchmark.csv',index=False); pd.DataFrame(worker_results).to_csv(OUT/'worker_benchmark.csv',index=False)
 print(json.dumps(out,indent=2)); print('OUTPUT=',OUT)
if __name__=='__main__': main()
