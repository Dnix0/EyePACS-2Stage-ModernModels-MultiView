from __future__ import annotations
from pathlib import Path
import json, math, os, random, hashlib, time, traceback
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import timm
from sklearn.metrics import roc_auc_score, confusion_matrix, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT=ROOT/'outputs_swinv2_base_direct_s1234_b16w2_v1'; OUT.mkdir(exist_ok=True)
MODEL_NAME='swinv2_base_window12to16_192to256.ms_in22k_ft_in1k'
SEED=1234; BATCH=16; WORKERS=2; INPUT=256; MAX_EPOCHS=50; PATIENCE=10
LR=5e-5; MIN_LR=1e-6; WARMUP=5; WD=0.05; DROP_PATH=0.2
PROTOCOL='SWINV2_BASE_DIRECT_S1234_B16W2_V1'


def sha256(p:Path):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()

def set_seed(seed):
 random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def seed_worker(wid):
 s=(SEED+wid)%2**32; random.seed(s); np.random.seed(s); torch.manual_seed(s)

def pick_col(df,names,required=True):
 for c in names:
  if c in df.columns:return c
 if required: raise KeyError(f'none of columns found: {names}')
 return None

class EyeDataset(Dataset):
 def __init__(self,df,tf): self.df=df.reset_index(drop=True); self.tf=tf
 def __len__(self): return len(self.df)
 def __getitem__(self,i):
  r=self.df.iloc[i]; im=Image.open(r['_path']).convert('RGB'); x=self.tf(im); y=torch.tensor([float(r['_y'])],dtype=torch.float32)
  return x,y,i

def transforms():
 mean=(0.485,0.456,0.406); std=(0.229,0.224,0.225)
 train=T.Compose([
  T.RandomResizedCrop(INPUT,scale=(0.8,1.0),ratio=(0.9,1.1),interpolation=T.InterpolationMode.BICUBIC),
  T.RandomHorizontalFlip(),
  T.RandAugment(num_ops=2,magnitude=9),
  T.ToTensor(),T.Normalize(mean,std),T.RandomErasing(p=0.25,value='random')])
 val=T.Compose([T.Resize(284,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(INPUT),T.ToTensor(),T.Normalize(mean,std)])
 return train,val

def exact_threshold(y,p):
 order=np.argsort(-p,kind='mergesort'); ys=y[order]; ps=p[order]
 tp=np.cumsum(ys); fp=np.cumsum(1-ys); pos=ys.sum(); fn=pos-tp
 f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp,dtype=float),where=(2*tp+fp+fn)>0)
 rec=np.divide(tp,pos,out=np.zeros_like(tp,dtype=float),where=pos>0)
 ends=np.r_[ps[1:]!=ps[:-1],True]; idx=np.where(ends)[0]
 best=idx[np.lexsort((ps[idx],-rec[idx],-f1[idx]))[0]]
 return float(ps[best])

def metrics(y,p,t):
 pred=(p>=t).astype(int); tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
 precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0; spec=tn/(tn+fp) if tn+fp else 0; f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
 return {'threshold':t,'n':len(y),'accuracy':(tn+tp)/len(y),'precision':precision,'recall':recall,'specificity':spec,'f1':f1,'auroc':roc_auc_score(y,p),'brier':brier_score_loss(y,p),'nll':log_loss(y,p,labels=[0,1]),'tn':tn,'fp':fp,'fn':fn,'tp':tp}

def lr_at(epoch):
 if epoch<WARMUP:return LR*(epoch+1)/WARMUP
 q=(epoch-WARMUP)/max(1,MAX_EPOCHS-WARMUP-1); return MIN_LR+0.5*(LR-MIN_LR)*(1+math.cos(math.pi*q))

def rng_state(gen):
 return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'loader':gen.get_state()}

def restore_rng(s,gen):
 random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'].cpu())
 if torch.cuda.is_available(): torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])
 gen.set_state(s['loader'].cpu())

def evaluate(model,loader,device,df):
 model.eval(); probs=np.empty(len(df),dtype=np.float64); ys=np.empty(len(df),dtype=np.int64)
 with torch.no_grad():
  for x,y,idx in loader:
   x=x.to(device,non_blocking=True)
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16): z=model(x)
   pr=torch.sigmoid(z.float()).cpu().numpy().reshape(-1); ids=idx.numpy(); probs[ids]=pr; ys[ids]=y.numpy().reshape(-1).astype(int)
 return ys,probs

def main():
 set_seed(SEED); device='cuda'; assert torch.cuda.is_available()
 m=pd.read_csv(MANIFEST); m=m.reset_index(names='manifest_row') if 'manifest_row' not in m else m
 split=pick_col(m,['split','data_split']); path=pick_col(m,['image_path','cached_path','path']); label=pick_col(m,['direct_target_geq2','label_geq2','target_geq2','y_true']); grade=pick_col(m,['dr_grade','grade']); patient=pick_col(m,['patient_id']); eye=pick_col(m,['eye'],False); image_name=pick_col(m,['image_name'],False)
 m['_path']=m[path].astype(str); m['_y']=m[label].astype(int)
 if image_name is None:m['image_name']=m['_path'].map(lambda x:Path(x).name); image_name='image_name'
 tr=m[m[split].astype(str).str.lower().isin(['train','training'])].copy(); va=m[m[split].astype(str).str.lower().isin(['val','valid','validation'])].copy()
 if len(tr)==0 or len(va)==0: raise RuntimeError(f'empty split train={len(tr)} val={len(va)}')
 train_tf,val_tf=transforms(); g=torch.Generator().manual_seed(SEED)
 train_loader=DataLoader(EyeDataset(tr,train_tf),batch_size=BATCH,shuffle=True,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2,worker_init_fn=seed_worker,generator=g)
 val_loader=DataLoader(EyeDataset(va,val_tf),batch_size=BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2,worker_init_fn=seed_worker)
 model=timm.create_model(MODEL_NAME,pretrained=True,num_classes=1,drop_path_rate=DROP_PATH).to(device)
 opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD); criterion=nn.BCEWithLogitsLoss()
 config={'protocol':PROTOCOL,'model':MODEL_NAME,'seed':SEED,'batch_size':BATCH,'workers':WORKERS,'input_size':INPUT,'precision':'bfloat16','optimizer':'AdamW','lr':LR,'min_lr':MIN_LR,'weight_decay':WD,'warmup_epochs':WARMUP,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'drop_path':DROP_PATH,'loss':'BCEWithLogitsLoss raw binary targets','augmentation':'RandomResizedCrop + HFlip + RandAugment(2,9) + RandomErasing0.25','threshold_policy':'exact_unique_F1_then_recall_then_lower_threshold','manifest_sha256':sha256(MANIFEST),'primary_split':'validation','protected_internal_access':False,'protected_external_access':False}
 start=0; best=None; bad=0; history=[]
 last=OUT/'last.pth'
 if last.exists():
  ck=torch.load(last,map_location='cpu',weights_only=False); model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); start=ck['epoch']+1; best=ck['best']; bad=ck['bad']; history=ck['history']; restore_rng(ck['rng'],g); print(f'[RESUME] epoch {start}')
 for epoch in range(start,MAX_EPOCHS):
  lr=lr_at(epoch)
  for pg in opt.param_groups:pg['lr']=lr
  model.train(); losses=[]; t0=time.time()
  for x,y,_ in train_loader:
   x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16): z=model(x); loss=criterion(z,y)
   loss.backward(); opt.step(); losses.append(float(loss.detach()))
  y,p=evaluate(model,val_loader,device,va); th=exact_threshold(y,p); met=metrics(y,p,th); row={'epoch':epoch,'train_loss':float(np.mean(losses)),'seconds':time.time()-t0,'lr':lr,**{'val_'+k:v for k,v in met.items()}}
  history.append(row); print(json.dumps(row)); (OUT/'history.json').write_text(json.dumps(history,indent=2))
  improved=best is None or met['f1']>best['f1']+1e-12
  if improved:
   best={**met,'epoch':epoch}; bad=0
   torch.save({'model':model.state_dict(),'best':best,'config':config},OUT/'best_f1.pth')
   pred=(p>=th).astype(int); out=va[['manifest_row',patient,grade,image_name,path]].copy(); out.columns=['manifest_row','patient_id','dr_grade','image_name','image_path']; out.insert(2,'eye',va[eye].astype(str).to_numpy() if eye else 'unknown'); out['y_true']=y; out['probability']=p; out['prediction']=pred; out.to_csv(OUT/'best_f1_validation_predictions.csv',index=False,float_format='%.17g')
   (OUT/'best_f1_metrics.json').write_text(json.dumps(best,indent=2))
  else: bad+=1
  torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best':best,'bad':bad,'history':history,'rng':rng_state(g),'config':config},last)
  if bad>=PATIENCE: print('[EARLY STOP]'); break
 result={'decision':'PASS','last_epoch':epoch,'best':best,'config':config}; (OUT/'RUN_COMPLETE.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); print('SwinV2 Base Direct Seed1234 completed.')
if __name__=='__main__':
 import multiprocessing as mp; mp.freeze_support(); main()
