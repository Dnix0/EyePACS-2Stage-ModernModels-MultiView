from pathlib import Path
import argparse, json, math, os, platform, random, subprocess, sys, time, traceback
import numpy as np, pandas as pd
import torch, timm
from PIL import Image
from torchvision import transforms as T

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_swinv2_batch_workers_protocol_v1'; OUT.mkdir(exist_ok=True)
MODEL='swinv2_base_window12to16_192to256.ms_in22k_ft_in1k'
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
BATCHES=[8,16,24,32]
WORKERS=[0,2,4,8]

class LoaderDS(torch.utils.data.Dataset):
 def __init__(self, paths):
  self.paths=paths
  self.tf=T.Compose([T.Resize((256,256),interpolation=T.InterpolationMode.BICUBIC),T.ToTensor(),T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
 def __len__(self): return len(self.paths)
 def __getitem__(self,i): return self.tf(Image.open(self.paths[i%len(self.paths)]).convert('RGB'))

def seed_worker(wid):
 seed=(42+wid)%2**32; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def gpu_child(bs):
 r={'batch_size':bs,'status':'ERROR'}
 try:
  torch.manual_seed(42); model=timm.create_model(MODEL,pretrained=True,num_classes=1).cuda().train()
  x=torch.randn(bs,3,256,256,device='cuda'); y=torch.randint(0,2,(bs,1),device='cuda').float()
  opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=.05)
  times=[]; torch.cuda.reset_peak_memory_stats()
  for i in range(10):
   opt.zero_grad(set_to_none=True); t=time.perf_counter()
   with torch.autocast('cuda',dtype=torch.bfloat16):
    z=model(x); loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
   loss.backward(); opt.step(); torch.cuda.synchronize()
   if i>=3: times.append(time.perf_counter()-t)
  r.update(status='PASS',step_sec_median=float(np.median(times)),step_sec_mean=float(np.mean(times)),images_per_sec=float(bs/np.mean(times)),loss_last=float(loss.detach()),peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,vram_fraction=torch.cuda.max_memory_allocated()/torch.cuda.get_device_properties(0).total_memory,loss_finite=bool(torch.isfinite(loss)))
 except torch.OutOfMemoryError as e:
  r.update(status='OOM',error=str(e))
 except Exception as e:
  r.update(error=repr(e),traceback=traceback.format_exc())
 print(json.dumps(r))

def loader_child(bs,w):
 r={'batch_size':bs,'workers':w,'status':'ERROR'}
 try:
  m=pd.read_csv(MANIFEST); m=m[m['split'].astype(str).str.lower().eq('train')]
  paths=m['image_path'].astype(str).tolist()
  if not paths: raise RuntimeError('no train paths')
  ds=LoaderDS(paths); kw=dict(batch_size=bs,shuffle=True,num_workers=w,pin_memory=True,worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(42))
  if w>0: kw.update(persistent_workers=True,prefetch_factor=2)
  t0=time.perf_counter(); ld=torch.utils.data.DataLoader(ds,**kw); it=iter(ld); first=next(it); startup=time.perf_counter()-t0
  vals=[]; n=0
  for i in range(130):
   t=time.perf_counter()
   try: b=next(it)
   except StopIteration: it=iter(ld); b=next(it)
   dt=time.perf_counter()-t
   if i>=10: vals.append(dt); n+=len(b)
  r.update(status='PASS',startup_sec=startup,steady_batch_sec_mean=float(np.mean(vals)),steady_batch_sec_median=float(np.median(vals)),images_per_sec=float(n/sum(vals)),images=n,batches=len(vals))
 except Exception as e:
  r.update(error=repr(e),traceback=traceback.format_exc())
 print(json.dumps(r))

def run_child(args):
 cmd=[sys.executable,__file__]+args
 p=subprocess.run(cmd,capture_output=True,text=True)
 lines=[x for x in p.stdout.splitlines() if x.strip().startswith('{')]
 if not lines:return {'status':'ERROR','returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
 return json.loads(lines[-1])

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--gpu',type=int); ap.add_argument('--loader',nargs=2,type=int); a=ap.parse_args()
 if a.gpu is not None:return gpu_child(a.gpu)
 if a.loader is not None:return loader_child(*a.loader)
 report={'protocol':'SWINV2_BATCH_WORKERS_PROTOCOL_AUDIT_V1','model':MODEL,'input_size':256,'precision':'BF16 autocast','optimizer':'AdamW','batch_candidates':BATCHES,'worker_candidates':WORKERS,'batch_results':[],'worker_results':[],'decision':'FAIL'}
 for b in BATCHES: report['batch_results'].append(run_child(['--gpu',str(b)]))
 passed=[r for r in report['batch_results'] if r.get('status')=='PASS' and r.get('vram_fraction',1)<.9]
 if not passed:
  report['blockers']=['no_batch_passed']; print(json.dumps(report,indent=2)); (OUT/'SWINV2_BATCH_WORKERS_PROTOCOL_AUDIT.json').write_text(json.dumps(report,indent=2)); return
 mx=max(r['images_per_sec'] for r in passed); near=[r for r in passed if r['images_per_sec']>=.97*mx]; batch=min(near,key=lambda r:r['peak_allocated_gb'])['batch_size']
 for w in WORKERS:
  for rep in range(3):
   z=run_child(['--loader',str(batch),str(w)]); z['repeat']=rep; report['worker_results'].append(z)
 gpu_ref=next(r['images_per_sec'] for r in passed if r['batch_size']==batch)
 summaries=[]
 for w in WORKERS:
  ok=[r for r in report['worker_results'] if r['workers']==w and r['status']=='PASS']
  if ok:summaries.append({'workers':w,'loader_ips_mean':float(np.mean([r['images_per_sec'] for r in ok])),'startup_sec_mean':float(np.mean([r['startup_sec'] for r in ok])),'supply_ratio':float(np.mean([r['images_per_sec'] for r in ok])/gpu_ref)})
 eligible=[r for r in summaries if r['supply_ratio']>=2]
 workers=min(eligible,key=lambda r:r['workers'])['workers'] if eligible else max(summaries,key=lambda r:r['loader_ips_mean'])['workers']
 report.update(worker_summary=summaries,recommendation={'batch_size':batch,'workers':workers,'gpu_images_per_sec':gpu_ref,'rule':'lowest-VRAM batch within 97% of max throughput; smallest workers with >=2x supply'},decision='PASS_TO_SWINV2_SEED42_PROTOCOL_LOCK')
 (OUT/'SWINV2_BATCH_WORKERS_PROTOCOL_AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2)); print('OUTPUT=',OUT)
if __name__=='__main__':
 import multiprocessing as mp; mp.freeze_support(); main()
