from pathlib import Path
import json, time, traceback, random, gc
import numpy as np, pandas as pd
from PIL import Image
import torch, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT=ROOT/'analysis_deit3_batch_workers_v1'; OUT.mkdir(exist_ok=True)
REPORT=OUT/'DEIT3_BATCH_WORKERS_AUDIT.json'
MODEL='deit3_base_patch16_224.fb_in22k_ft_in1k'; SEED=42
CANDIDATES=[(16,2),(16,4),(24,2),(24,4),(32,2),(32,4)]
WARMUP=5; MEASURE=20

class DS(Dataset):
 def __init__(self,df,tf): self.df=df.reset_index(drop=True); self.tf=tf
 def __len__(self): return len(self.df)
 def __getitem__(self,i):
  r=self.df.iloc[i]
  return self.tf(Image.open(r['_path']).convert('RGB')), torch.tensor([float(r['_y'])])

def pick(df,names):
 for c in names:
  if c in df: return c
 raise KeyError(names)
def worker_init(w):
 s=SEED+w; random.seed(s); np.random.seed(s); torch.manual_seed(s)
def cleanup():
 gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

def test(df,batch,workers):
 cleanup(); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
 tf=T.Compose([T.RandomResizedCrop(224,scale=(.7,1.0),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
 g=torch.Generator().manual_seed(SEED)
 kwargs=dict(batch_size=batch,shuffle=True,num_workers=workers,pin_memory=True,drop_last=True,worker_init_fn=worker_init,generator=g)
 if workers>0: kwargs.update(persistent_workers=True,prefetch_factor=2)
 loader=DataLoader(DS(df,tf),**kwargs)
 model=timm.create_model(MODEL,pretrained=True,num_classes=1,drop_path_rate=.2).cuda().train()
 opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.05)
 it=iter(loader); times=[]; finite=True
 for step in range(WARMUP+MEASURE):
  t=time.perf_counter(); x,y=next(it); x=x.cuda(non_blocking=True); y=y.cuda(non_blocking=True)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16): z=model(x); loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),y)
  loss.backward(); opt.step(); torch.cuda.synchronize()
  finite=finite and bool(torch.isfinite(loss).item())
  if step>=WARMUP: times.append(time.perf_counter()-t)
 peak_a=torch.cuda.max_memory_allocated()/1024**3; peak_r=torch.cuda.max_memory_reserved()/1024**3
 sec=float(np.mean(times)); result={'batch_size':batch,'workers':workers,'status':'PASS' if finite else 'NONFINITE','mean_step_seconds':sec,'images_per_second':batch/sec,'peak_allocated_gb':peak_a,'peak_reserved_gb':peak_r,'loss_last':float(loss.item())}
 del model,opt,loader,it,x,y,z,loss; cleanup(); return result

def main():
 r={'protocol':'DEIT3_BATCH_WORKERS_AUDIT_V1','decision':'FAIL','model':MODEL,'train_access':True,'validation_access':False,'internal_access':False,'external_access':False,'warmup_steps':WARMUP,'measured_steps':MEASURE,'candidates':[]}
 try:
  if not MANIFEST.exists(): raise FileNotFoundError(MANIFEST)
  m=pd.read_csv(MANIFEST); split=pick(m,['split','data_split']); path=pick(m,['image_path','cached_path','path']); label=pick(m,['direct_target_geq2','label_geq2','target_geq2','y_true'])
  d=m[m[split].astype(str).str.lower().isin({'train','training'})].copy(); d['_path']=d[path].astype(str); d['_y']=d[label].astype(int)
  if len(d)==0: raise RuntimeError('No train rows found')
  r['train_rows']=len(d)
  for b,w in CANDIDATES:
   try: result=test(d,b,w)
   except torch.cuda.OutOfMemoryError:
    result={'batch_size':b,'workers':w,'status':'OOM'}; cleanup()
   except Exception as e:
    result={'batch_size':b,'workers':w,'status':'ERROR','error':repr(e)}; cleanup()
   r['candidates'].append(result); print(json.dumps(result,ensure_ascii=False))
  passed=[x for x in r['candidates'] if x.get('status')=='PASS']
  if not passed: raise RuntimeError('No candidate passed')
  # Highest throughput with at least 1.5 GiB reserved-memory margin on a nominal 24 GiB GPU; otherwise fastest passing.
  safe=[x for x in passed if x['peak_reserved_gb']<=22.5]
  chosen=max(safe or passed,key=lambda x:x['images_per_second'])
  r['selected']=chosen; r['selection_rule']='highest measured images/sec among PASS candidates with peak_reserved_gb <= 22.5, else fastest PASS'; r['decision']='PASS_TO_DEIT3_DIRECT_S42_BUILD'
 except Exception as e:
  r['fatal_error']=repr(e); r['traceback']=traceback.format_exc()
 finally:
  REPORT.write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(r,indent=2,ensure_ascii=False)); print('OUTPUT=',OUT)
if __name__=='__main__':
 import multiprocessing as mp; mp.freeze_support(); main()
