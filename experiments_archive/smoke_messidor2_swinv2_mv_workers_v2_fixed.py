from __future__ import annotations
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'MESSIDOR2_EXTERNAL_MANIFEST_STEM_ALIGNED.csv'
CACHE=Path(r'D:\EyePACS_CACHE\external\messidor2_mv_native_clahe_cache_v1')
RUNNER=ROOT/'run_swinv2_mv_equalmean_twostage_multiseed_locked.py'
CKPT=ROOT/'outputs_swinv2_mv_equalmean_twostage_s42_v1_stage1_b4w4a4_batched'/'best_f1.pth'
OUT=ROOT/'analysis_messidor2_swinv2_mv_workers_smoke_v1'
BATCH=4; N=64

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def load_module():
 spec=importlib.util.spec_from_file_location('mv_runner',RUNNER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def infer(mod,model,df,workers):
 ds=mod.MultiViewDataset(df,False,'stage1',CACHE)
 kwargs=dict(dataset=ds,batch_size=BATCH,shuffle=False,num_workers=workers,pin_memory=True,persistent_workers=workers>0)
 if workers>0:kwargs['prefetch_factor']=2
 dl=DataLoader(**kwargs);p=np.empty(len(df),float);order=[];t=time.perf_counter()
 with torch.inference_mode():
  for x,_y,idx in dl:
   order.extend(idx.numpy().tolist())
   with torch.autocast('cuda',dtype=torch.bfloat16):z,_=model(x.cuda(non_blocking=True))
   p[idx.numpy()]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
 torch.cuda.synchronize();return p,order,time.perf_counter()-t

def main():
 if os.name=='nt' and CACHE.drive.upper()!='D:':raise RuntimeError(f'CACHE must be D drive: {CACHE}')
 for p in [MANIFEST,RUNNER,CKPT]:
  if not p.exists():raise FileNotFoundError(p)
 d=pd.read_csv(MANIFEST);d=d[d.primary_eligible.astype(str).str.lower().isin(['true','1'])].copy().reset_index(drop=True).iloc[:N].copy()
 if len(d)!=N or d.image_id.duplicated().any():raise RuntimeError('Smoke sample audit failed')
 missing=[str(CACHE/(str(x)+'.png')) for x in d.image_id if not (CACHE/(str(x)+'.png')).is_file()]
 if missing:raise FileNotFoundError(f'{len(missing)} cache misses')
 # MultiViewDataset expects an `image` key for cache naming.
 d['image']=d.image_id.astype(str)
 # External manifest has one source path; the training dataset API requires both keys.
 d['original_image_path']=d['image_path'].astype(str)
 mod=load_module();payload=torch.load(CKPT,map_location='cpu',weights_only=False)
 model=mod.SwinMVEqualMean('batched').cuda().eval();model.load_state_dict(payload['model'])
 p0,o0,t0=infer(mod,model,d,0);p4,o4,t4=infer(mod,model,d,4)
 diff=np.abs(p0-p4);same_order=(o0==o4==list(range(N)));same_pred=bool(np.array_equal(p0>=.5,p4>=.5))
 audit={'decision':'PASS' if same_order and same_pred and float(diff.max())<=1e-6 else 'FAIL','n':N,'batch':BATCH,'workers_reference':0,'workers_candidate':4,'same_order':same_order,'duplicates':int(d.image_id.duplicated().sum()),'cache_misses':0,'max_abs_probability_difference':float(diff.max()),'mean_abs_probability_difference':float(diff.mean()),'binary_predictions_identical_at_0.5':same_pred,'seconds_workers0':t0,'seconds_workers4':t4,'images_per_second_workers0':N/t0,'images_per_second_workers4':N/t4,'checkpoint':str(CKPT),'checkpoint_sha256':sha256(CKPT),'manifest_sha256':sha256(MANIFEST),'cache_root':str(CACHE)}
 OUT.mkdir(exist_ok=True);(OUT/'MESSIDOR2_SWINV2_MV_WORKERS_SMOKE_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 pd.DataFrame({'image_id':d.image_id.astype(str),'p_workers0':p0,'p_workers4':p4,'abs_diff':diff}).to_csv(OUT/'MESSIDOR2_SWINV2_MV_WORKERS_SMOKE_PREDICTIONS.csv',index=False,float_format='%.17g')
 print(json.dumps(audit,indent=2))
 if audit['decision']!='PASS':raise SystemExit(2)
if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();main()
