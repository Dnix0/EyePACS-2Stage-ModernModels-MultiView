from __future__ import annotations
import gc, json, multiprocessing as mp, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import run_convnext_joint_cumulative_ordinal_s42_v1 as R

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_convnext_joint_workers_windows_v2'
OUT.mkdir(exist_ok=True)
BATCHES=[4,8,12]
WORKERS=[0,2,4,8]
REPEATS=3
LOADER_BATCHES=120

def one_run(train_df,batch,workers,repeat):
 result={'batch_size':batch,'workers':workers,'repeat':repeat,'status':'FAIL'}
 try:
  ds=R.FundusDataset(train_df,True)
  kwargs=dict(batch_size=batch,shuffle=True,num_workers=workers,pin_memory=True,
              generator=torch.Generator().manual_seed(R.SEED+repeat),
              persistent_workers=workers>0)
  if workers>0:
   kwargs['worker_init_fn']=R.worker_init
   kwargs['prefetch_factor']=2
  loader=DataLoader(ds,**kwargs)
  it=iter(loader); n=0; steady=[]
  t0=time.perf_counter(); first=next(it); startup=time.perf_counter()-t0; n+=len(first[0])
  for _ in range(LOADER_BATCHES-1):
   t=time.perf_counter()
   try: b=next(it)
   except StopIteration: break
   steady.append(time.perf_counter()-t); n+=len(b[0])
  elapsed=startup+sum(steady)
  result.update(status='PASS',startup_sec=startup,
                steady_batch_sec_median=float(np.median(steady)),
                steady_batch_sec_mean=float(np.mean(steady)),
                images_per_sec=float(n/elapsed),images=n,batches=1+len(steady))
  del loader,it,ds
 except Exception as e:
  result.update(status='ERROR',error=repr(e),traceback=traceback.format_exc())
 finally:
  gc.collect()
 return result

def main():
 R.seed_all(R.SEED)
 df=pd.read_csv(R.MANIFEST); split_col=R.find_col(df,['split','patient_split','set'])
 train_df=df[df[split_col].astype(str).str.lower().isin(['train','training'])].copy()
 rows=[]
 for b in BATCHES:
  for w in WORKERS:
   for r in range(REPEATS):
    print(f'[WORKER AUDIT] batch={b} workers={w} repeat={r+1}/{REPEATS}',flush=True)
    rows.append(one_run(train_df,b,w,r))
 raw=pd.DataFrame(rows); raw.to_csv(OUT/'worker_benchmark_raw.csv',index=False)
 good=raw[raw.status.eq('PASS')]
 summary=good.groupby(['batch_size','workers'],as_index=False).agg(
   repeats=('images_per_sec','size'),images_per_sec_mean=('images_per_sec','mean'),
   images_per_sec_std=('images_per_sec','std'),startup_sec_mean=('startup_sec','mean'),
   steady_batch_sec_median=('steady_batch_sec_median','median'))
 summary.to_csv(OUT/'worker_benchmark_summary.csv',index=False)
 picks=[]
 for b,g in summary.groupby('batch_size'):
  best=g.sort_values(['images_per_sec_mean','workers'],ascending=[False,True]).iloc[0]
  picks.append({'batch_size':int(b),'recommended_workers':int(best.workers),
                'images_per_sec_mean':float(best.images_per_sec_mean)})
 result={'protocol':'CONVNEXT_JOINT_WORKERS_WINDOWS_V2','python_start_method':'spawn',
         'batch_candidates':BATCHES,'worker_candidates':WORKERS,'repeats':REPEATS,
         'loader_batches_per_repeat':LOADER_BATCHES,'recommendations':picks,
         'selection_rule':'highest mean loader images/sec across 3 repeats; ties favor fewer workers'}
 (OUT/'worker_audit_v2.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(summary.to_string(index=False),flush=True); print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
 mp.freeze_support()
 main()
