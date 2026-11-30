from pathlib import Path
import json, time, traceback, random, gc
import numpy as np
import pandas as pd
from PIL import Image
import torch, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
PREREQ=ROOT/'analysis_maxvit_hybrid_prerequisites_v1'/'MAXVIT_HYBRID_PREREQUISITE_AUDIT.json'
OUT=ROOT/'analysis_maxvit_batch_workers_v1';OUT.mkdir(exist_ok=True)
RESULT=OUT/'MAXVIT_BATCH_WORKERS_AUDIT.json'
SEED=42; CANDIDATES=[(2,2),(2,4),(4,2),(4,4),(6,2),(6,4),(8,2),(8,4)]; WARMUP=3; STEPS=10
class DS(Dataset):
 def __init__(self,df,tf):self.df=df.reset_index(drop=True);self.tf=tf
 def __len__(self):return len(self.df)
 def __getitem__(self,i):
  r=self.df.iloc[i];return self.tf(Image.open(r['_path']).convert('RGB')),torch.tensor([float(r['_y'])])
def pick(df,names):
 for c in names:
  if c in df:return c
 raise KeyError(names)
def wi(w):
 s=SEED+w;random.seed(s);np.random.seed(s);torch.manual_seed(s)
def main():
 report={'protocol':'MAXVIT_BATCH_WORKERS_AUDIT_V1','decision':'FAIL','data_access':{'train':True,'validation':False,'internal':False,'external':False},'candidates':[]}
 try:
  if not PREREQ.exists():raise FileNotFoundError(PREREQ)
  pre=json.load(open(PREREQ,encoding='utf-8'))
  if pre.get('decision')!='PASS_TO_MAXVIT_BATCH_WORKERS_AUDIT':raise RuntimeError('Prerequisite audit not passed')
  model_name=pre['selected_model'];cfg=pre['data_config'];size=int(cfg['input_size'][-1]);mean=tuple(cfg['mean']);std=tuple(cfg['std'])
  report['model']=model_name;report['input_size']=size;report['normalization']={'mean':mean,'std':std}
  m=pd.read_csv(MANIFEST);split=pick(m,['split','data_split']);path=pick(m,['image_path','cached_path','path']);label=pick(m,['direct_target_geq2','label_geq2','target_geq2','y_true'])
  d=m[m[split].astype(str).str.lower().isin({'train','training'})].copy();d['_path']=d[path].astype(str);d['_y']=d[label].astype(int)
  if len(d)==0:raise RuntimeError('Train split empty')
  tf=T.Compose([T.RandomResizedCrop(size,scale=(.8,1.0),ratio=(.9,1.1),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.ToTensor(),T.Normalize(mean,std)])
  report['train_n']=len(d)
  for batch,workers in CANDIDATES:
   row={'batch_size':batch,'workers':workers,'status':'FAIL'}
   try:
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    gen=torch.Generator().manual_seed(SEED)
    ld=DataLoader(DS(d,tf),batch_size=batch,shuffle=True,num_workers=workers,pin_memory=True,persistent_workers=workers>0,prefetch_factor=2 if workers>0 else None,worker_init_fn=wi if workers>0 else None,generator=gen,drop_last=True)
    model=timm.create_model(model_name,pretrained=True,num_classes=1).cuda().train();opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.05)
    it=iter(ld);times=[];losses=[];torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    for step in range(WARMUP+STEPS):
     x,y=next(it);t0=time.perf_counter();x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
     with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),y)
     if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
     loss.backward();opt.step();torch.cuda.synchronize();dt=time.perf_counter()-t0
     if step>=WARMUP:times.append(dt);losses.append(float(loss))
    avg=float(np.mean(times));row.update(status='PASS',avg_step_seconds=avg,images_per_second=batch/avg,peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,last_loss=losses[-1])
   except torch.cuda.OutOfMemoryError as e:
    row.update(status='OOM',error=repr(e))
   except Exception as e:
    row.update(status='FAIL',error=repr(e),traceback=traceback.format_exc())
   finally:
    report['candidates'].append(row)
    for name in ['model','opt','ld','it','x','y','z','loss']:
     if name in locals():
      try:del locals()[name]
      except:pass
    gc.collect();torch.cuda.empty_cache()
  passed=[x for x in report['candidates'] if x['status']=='PASS' and x['peak_reserved_gb']<=14.5]
  if not passed:raise RuntimeError('No safe candidate passed')
  best=max(passed,key=lambda x:x['images_per_second'])
  report['selected']={'batch_size':best['batch_size'],'workers':best['workers'],'images_per_second':best['images_per_second'],'peak_reserved_gb':best['peak_reserved_gb'],'selection_rule':'highest throughput among PASS candidates with peak reserved <=14.5 GB'}
  report['decision']='PASS_TO_MAXVIT_DIRECT_S42_BUILD'
 except Exception as e:
  report['fatal_error']=repr(e);report['traceback']=traceback.format_exc()
 finally:
  RESULT.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(report,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();main()
