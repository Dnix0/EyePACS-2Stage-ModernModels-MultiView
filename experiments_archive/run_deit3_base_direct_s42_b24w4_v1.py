from __future__ import annotations
from pathlib import Path
import json, random, time, math, hashlib, traceback
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import timm
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT=ROOT/'outputs_deit3_base_direct_s42_b24w4_v1'; OUT.mkdir(exist_ok=True)
MODEL_NAME='deit3_base_patch16_224.fb_in22k_ft_in1k'
SEED=42; INPUT=224; BATCH=24; WORKERS=4
LR=5e-5; MIN_LR=1e-6; WD=.05; WARMUP=5; MAX_EPOCHS=50; PATIENCE=10; DROP_PATH=.2
PROTOCOL='DEIT3_BASE_DIRECT_S42_B24W4_V1'

class DS(Dataset):
 def __init__(self,df,tf): self.df=df.reset_index(drop=True); self.tf=tf
 def __len__(self): return len(self.df)
 def __getitem__(self,i):
  r=self.df.iloc[i]
  x=self.tf(Image.open(r['_path']).convert('RGB'))
  return x, torch.tensor([float(r['_y'])]), i

def pick(df,names,required=True):
 for c in names:
  if c in df: return c
 if required: raise KeyError(names)
 return None

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()

def seed_all(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def worker_init(w):
 s=SEED+w;random.seed(s);np.random.seed(s);torch.manual_seed(s)

def lr_at(epoch):
 if epoch<WARMUP:return LR*(epoch+1)/WARMUP
 q=(epoch-WARMUP)/max(1,MAX_EPOCHS-WARMUP-1)
 return MIN_LR+.5*(LR-MIN_LR)*(1+math.cos(math.pi*q))

def exact_threshold(y,p):
 order=np.argsort(-p,kind='mergesort'); ys=y[order]; ps=p[order]
 tp=np.cumsum(ys);fp=np.cumsum(1-ys);total=int(y.sum());fn=total-tp
 f1=2*tp/np.maximum(1,2*tp+fp+fn);rec=tp/max(1,total)
 end=np.r_[ps[:-1]!=ps[1:],True];idx=np.where(end)[0]
 # max F1, then recall, then lower threshold
 best=sorted(idx,key=lambda i:(float(f1[i]),float(rec[i]),-float(ps[i])),reverse=True)[0]
 return float(ps[best])

def metrics(y,p,t):
 q=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
 return {'threshold':t,'n':len(y),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}

def rng_state(loader_gen):
 return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'loader_generator':loader_gen.get_state()}
def restore_rng(r,loader_gen):
 random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'].cpu())
 torch.cuda.set_rng_state_all([x.cpu() for x in r['cuda']]);loader_gen.set_state(r['loader_generator'].cpu())

def main():
 seed_all(SEED)
 m=pd.read_csv(MANIFEST)
 if 'manifest_row' not in m:m=m.reset_index(names='manifest_row')
 split=pick(m,['split','data_split']);path=pick(m,['image_path','cached_path','path']);label=pick(m,['direct_target_geq2','label_geq2','target_geq2','y_true']);patient=pick(m,['patient_id']);eye=pick(m,['eye'],False);grade=pick(m,['dr_grade','grade']);image=pick(m,['image_name'],False)
 m['_path']=m[path].astype(str);m['_y']=m[label].astype(int)
 tr=m[m[split].astype(str).str.lower().isin({'train','training'})].copy();va=m[m[split].astype(str).str.lower().isin({'validation','val'})].copy()
 if not len(tr) or not len(va):raise RuntimeError('Train/Validation split missing')
 train_tf=T.Compose([T.RandomResizedCrop(INPUT,scale=(.7,1.0),ratio=(.9,1.1),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.RandAugment(2,9),T.ToTensor(),T.RandomErasing(p=.25),T.Normalize((.485,.456,.406),(.229,.224,.225))])
 val_tf=T.Compose([T.Resize(248,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(INPUT),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
 gen=torch.Generator().manual_seed(SEED)
 trl=DataLoader(DS(tr,train_tf),batch_size=BATCH,shuffle=True,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2,drop_last=False,worker_init_fn=worker_init,generator=gen)
 val=DataLoader(DS(va,val_tf),batch_size=BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2)
 model=timm.create_model(MODEL_NAME,pretrained=True,num_classes=1,drop_path_rate=DROP_PATH).cuda()
 opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)
 start=0;best=None;counter=0;history=[]
 last=OUT/'last.pth'
 config={'protocol':PROTOCOL,'model':MODEL_NAME,'seed':SEED,'batch_size':BATCH,'workers':WORKERS,'input_size':INPUT,'precision':'bfloat16','optimizer':'AdamW','lr':LR,'min_lr':MIN_LR,'weight_decay':WD,'warmup_epochs':WARMUP,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'drop_path':DROP_PATH,'loss':'BCEWithLogitsLoss raw binary targets','augmentation':'RandomResizedCrop + HFlip + RandAugment(2,9) + RandomErasing0.25','threshold_policy':'exact_unique_F1_then_recall_then_lower_threshold','manifest_sha256':sha(MANIFEST),'primary_split':'validation','protected_internal_access':False,'protected_external_access':False}
 if last.exists():
  c=torch.load(last,map_location='cpu',weights_only=False)
  if c['config']!=config:raise RuntimeError('Resume config mismatch')
  model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);start=c['epoch']+1;best=c['best'];counter=c['counter'];history=c['history'];restore_rng(c['rng'],gen);print('[RESUME] epoch',start)
 for epoch in range(start,MAX_EPOCHS):
  lr=lr_at(epoch)
  for g in opt.param_groups:g['lr']=lr
  model.train();tot=0.;n=0;t0=time.time()
  for x,y,_ in trl:
   x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),y)
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   loss.backward();opt.step();tot+=float(loss)*len(x);n+=len(x)
  model.eval();ys=np.empty(len(va),int);ps=np.empty(len(va),float)
  with torch.no_grad():
   for x,y,idx in val:
    with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x.cuda(non_blocking=True))
    ii=idx.numpy();ys[ii]=y.numpy().reshape(-1).astype(int);ps[ii]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
  threshold=exact_threshold(ys,ps);mm=metrics(ys,ps,threshold)
  row={'epoch':epoch,'train_loss':tot/n,'seconds':time.time()-t0,'lr':lr,**{'val_'+k:v for k,v in mm.items()}}
  history.append(row);print(json.dumps(row,ensure_ascii=False))
  improved=best is None or mm['f1']>best['f1']+1e-12
  if improved:
   best={**mm,'epoch':epoch};counter=0
   torch.save({'model':model.state_dict(),'epoch':epoch,'best':best,'config':config},OUT/'best_f1.pth')
   q=va[['manifest_row',patient,grade,path]].copy();q.columns=['manifest_row','patient_id','dr_grade','image_path'];q.insert(2,'eye',va[eye].astype(str).to_numpy() if eye else 'unknown');q.insert(4,'image_name',va[image].astype(str).to_numpy() if image else va['_path'].map(lambda s:Path(s).name).to_numpy());q['y_true']=ys;q['probability']=ps;q['prediction']=(ps>=threshold).astype(int);q.to_csv(OUT/'best_f1_validation_predictions.csv',index=False,float_format='%.17g')
   (OUT/'best_f1_metrics.json').write_text(json.dumps(best,indent=2),encoding='utf-8')
  else:counter+=1
  torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best':best,'counter':counter,'history':history,'rng':rng_state(gen),'config':config},last)
  (OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
  if counter>=PATIENCE:print('[EARLY STOP]');break
 complete={'decision':'PASS','last_epoch':history[-1]['epoch'],'best':best,'config':config}
 (OUT/'RUN_COMPLETE.json').write_text(json.dumps(complete,indent=2),encoding='utf-8');print(json.dumps(complete,indent=2));print('DeiT III Base Direct Seed42 completed.')
if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support()
 try:main()
 except Exception:
  (OUT/'FATAL_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
