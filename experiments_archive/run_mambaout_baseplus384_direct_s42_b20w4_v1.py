from __future__ import annotations
from pathlib import Path
import json, hashlib, random, time, traceback
import numpy as np, pandas as pd
from PIL import Image
import torch, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT=ROOT/'outputs_mambaout_baseplus384_direct_s42_b20w4_v1';OUT.mkdir(exist_ok=True)
MODEL='mambaout_base_plus_rw.sw_e150_r384_in12k_ft_in1k';SEED=42;BATCH=20;WORKERS=4;SIZE=384
MAX_EPOCHS=50;WARMUP=5;PATIENCE=10;LR=5e-5;MIN_LR=1e-6;WD=.05;DROP=.2
CONFIG={'protocol':'MAMBAOUT_BASEPLUS384_DIRECT_S42_B20W4_V1','model':MODEL,'seed':SEED,'batch_size':BATCH,'workers':WORKERS,'input_size':SIZE,'precision':'bfloat16','optimizer':'AdamW','lr':LR,'min_lr':MIN_LR,'weight_decay':WD,'warmup_epochs':WARMUP,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'drop_path':DROP,'loss':'BCEWithLogitsLoss raw binary targets','augmentation':'RandomResizedCrop + HFlip + RandAugment(2,9) + RandomErasing0.25','threshold_policy':'exact_unique_F1_then_recall_then_lower_threshold','primary_split':'validation','protected_internal_access':False,'protected_external_access':False}

class DS(Dataset):
 def __init__(self,d,tf):self.d=d.reset_index(drop=True);self.tf=tf
 def __len__(self):return len(self.d)
 def __getitem__(self,i):
  r=self.d.iloc[i];x=self.tf(Image.open(r['_path']).convert('RGB'));return x,torch.tensor([float(r['_y'])]),i

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def pick(d,names,req=True):
 for c in names:
  if c in d:return c
 if req:raise KeyError(names)
 return None
def worker(w):
 s=SEED+w;random.seed(s);np.random.seed(s);torch.manual_seed(s)
def set_seed():
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
def metrics(y,p,t):
 q=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
 return {'threshold':float(t),'n':len(y),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def exact(y,p):
 best=None
 for t in np.unique(p):
  m=metrics(y,p,t);key=(m['f1'],m['recall'],-t)
  if best is None or key>best[0]:best=(key,m)
 return best[1]
def lr_factor(epoch):
 if epoch<WARMUP:return (epoch+1)/WARMUP
 progress=(epoch-WARMUP)/max(1,MAX_EPOCHS-WARMUP-1)
 return MIN_LR/LR+(1-MIN_LR/LR)*.5*(1+np.cos(np.pi*progress))
def rng_state(g):return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'loader':g.get_state()}
def save(path,model,opt,epoch,best,counter,history,g):
 torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best':best,'counter':counter,'history':history,'rng':rng_state(g),'config':CONFIG},path)
def main():
 try:
  set_seed();m=pd.read_csv(MANIFEST);CONFIG['manifest_sha256']=sha(MANIFEST)
  split=pick(m,['split','data_split']);path=pick(m,['image_path','cached_path','path']);label=pick(m,['direct_target_geq2','label_geq2','target_geq2','y_true']);patient=pick(m,['patient_id']);eye=pick(m,['eye'],False);grade=pick(m,['dr_grade','grade']);image=pick(m,['image_name'],False)
  tr=m[m[split].astype(str).str.lower().eq('train')].copy();va=m[m[split].astype(str).str.lower().isin(['val','validation'])].copy()
  for d in [tr,va]:d['_path']=d[path].astype(str);d['_y']=d[label].astype(int)
  train_tf=T.Compose([T.RandomResizedCrop(SIZE,scale=(.8,1),ratio=(.9,1.1),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.RandAugment(2,9),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225)),T.RandomErasing(p=.25)])
  val_tf=T.Compose([T.Resize((SIZE,SIZE),interpolation=T.InterpolationMode.BICUBIC),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
  g=torch.Generator().manual_seed(SEED)
  train=DataLoader(DS(tr,train_tf),batch_size=BATCH,shuffle=True,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2,drop_last=False,worker_init_fn=worker,generator=g)
  val=DataLoader(DS(va,val_tf),batch_size=BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2,worker_init_fn=worker)
  model=timm.create_model(MODEL,pretrained=True,num_classes=1,drop_path_rate=DROP).cuda();opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD);crit=torch.nn.BCEWithLogitsLoss()
  start=0;best=None;counter=0;history=[];last=OUT/'last.pth'
  if last.exists():
   ck=torch.load(last,map_location='cpu',weights_only=False)
   if ck['config']!=CONFIG:raise RuntimeError('resume config mismatch')
   model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['epoch']+1;best=ck['best'];counter=ck['counter'];history=ck['history'];random.setstate(ck['rng']['python']);np.random.set_state(ck['rng']['numpy']);torch.set_rng_state(ck['rng']['torch']);torch.cuda.set_rng_state_all(ck['rng']['cuda']);g.set_state(ck['rng']['loader']);print('[RESUME] epoch',start)
  for epoch in range(start,MAX_EPOCHS):
   fac=lr_factor(epoch)
   for pg in opt.param_groups:pg['lr']=LR*fac
   model.train();losses=[];t0=time.time()
   for x,y,_ in train:
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x.cuda(non_blocking=True));loss=crit(z.float(),y.cuda(non_blocking=True))
    loss.backward();opt.step();losses.append(float(loss.detach().cpu()))
   model.eval();ys=np.empty(len(va),int);ps=np.empty(len(va),float)
   with torch.no_grad():
    for x,y,idx in val:
     with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x.cuda(non_blocking=True))
     ii=idx.numpy();ys[ii]=y.numpy().reshape(-1).astype(int);ps[ii]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
   met=exact(ys,ps);row={'epoch':epoch,'train_loss':float(np.mean(losses)),'seconds':time.time()-t0,'lr':LR*fac,**{'val_'+k:v for k,v in met.items()}};history.append(row);print(json.dumps(row))
   improved=best is None or met['f1']>best['f1']
   if improved:
    best={**met,'epoch':epoch};counter=0;save(OUT/'best_f1.pth',model,opt,epoch,best,counter,history,g)
    out=va.copy();out2=pd.DataFrame({'manifest_row':out.index,'patient_id':out[patient].to_numpy(),'eye':out[eye].to_numpy() if eye else 'unknown','dr_grade':out[grade].to_numpy(),'image_name':out[image].to_numpy() if image else out['_path'].map(lambda x:Path(x).name),'image_path':out['_path'].to_numpy(),'y_true':ys,'probability':ps,'prediction':(ps>=met['threshold']).astype(int)})
    out2.to_csv(OUT/'best_f1_validation_predictions.csv',index=False,float_format='%.17g');(OUT/'best_f1_metrics.json').write_text(json.dumps(best,indent=2),encoding='utf-8')
   else:counter+=1
   save(last,model,opt,epoch,best,counter,history,g);(OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
   if counter>=PATIENCE:print('[EARLY STOP]');break
  result={'decision':'PASS','last_epoch':history[-1]['epoch'],'best':best,'config':CONFIG};(OUT/'RUN_COMPLETE.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));print('MambaOut Base Plus 384 Direct Seed42 completed.')
 except Exception:
  (OUT/'FATAL_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();main()
