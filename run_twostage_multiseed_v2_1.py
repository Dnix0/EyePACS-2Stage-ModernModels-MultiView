from __future__ import annotations
import argparse, hashlib, json, math, random, subprocess, sys, time, multiprocessing as mp
from functools import partial
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import timm
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss
ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
MAX_EPOCHS=50; PATIENCE=10; LR=5e-5; MIN_LR=1e-6; WARMUP=5; WD=.05; DROP=.2
BUILTIN={
 'maxvit':dict(model='maxvit_base_tf_384.in21k_ft_in1k',size=384,batch=8,workers=4,norm='half',resize=424,tag='MAXVIT_BASE384'),
 'swinv2':dict(model='swinv2_base_window12to16_192to256.ms_in22k_ft_in1k',size=256,batch=16,workers=2,norm='imagenet',resize=284,tag='SWINV2_BASE'),
}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def load_models(path=None):
 m=dict(BUILTIN)
 if path:
  extra=json.loads(Path(path).read_text(encoding='utf-8'))
  for k,v in extra.items(): m[k.lower()]=v
 return m
def seed_all(s):
 random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
 torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
def seed_worker(worker_id, base_seed):
 s=(int(base_seed)+int(worker_id))%2**32
 random.seed(s); np.random.seed(s); torch.manual_seed(s)
def pick(d,names):
 for x in names:
  if x in d.columns:return x
 raise KeyError(names)
class DS(Dataset):
 def __init__(self,d,tf): self.d=d.reset_index(drop=True); self.tf=tf
 def __len__(self): return len(self.d)
 def __getitem__(self,i):
  r=self.d.iloc[i]; x=self.tf(Image.open(r['_path']).convert('RGB'))
  return x,torch.tensor(float(r['_y']),dtype=torch.float32),i
def exact_threshold(y,p):
 o=np.argsort(-p); ys=y[o]; ps=p[o]; tp=np.cumsum(ys==1); fp=np.cumsum(ys==0); fn=int((y==1).sum())-tp
 last=np.r_[ps[:-1]!=ps[1:],True]; idx=np.where(last)[0]
 f=2*tp[idx]/np.maximum(1,2*tp[idx]+fp[idx]+fn[idx]); r=tp[idx]/np.maximum(1,tp[idx]+fn[idx])
 best=np.lexsort((ps[idx],-r,-f))[0]; return float(ps[idx][best])
def met(y,p,t):
 q=(p>=t).astype(int); tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
 return {'threshold':float(t),'n':len(y),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def tfs(cfg):
 mean,std=((.5,.5,.5),(.5,.5,.5)) if cfg['norm']=='half' else ((.485,.456,.406),(.229,.224,.225))
 tr=T.Compose([T.RandomResizedCrop(cfg['size'],scale=(.8,1),ratio=(.9,1.1),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.RandAugment(2,9),T.ToTensor(),T.RandomErasing(p=.25,value='random'),T.Normalize(mean,std)])
 va=T.Compose([T.Resize(cfg['resize'],interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(cfg['size']),T.ToTensor(),T.Normalize(mean,std)])
 return tr,va
def lr_at(ep):
 if ep<WARMUP:return LR*(ep+1)/WARMUP
 q=(ep-WARMUP)/max(1,MAX_EPOCHS-WARMUP-1); return MIN_LR+.5*(LR-MIN_LR)*(1+math.cos(math.pi*q))
def rng_state(g):return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'loader':g.get_state()}
def restore_rng(s,g):
 random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']]);g.set_state(s['loader'].cpu())
def evaluate(model,loader):
 model.eval();yy=[];pp=[];ii=[]
 with torch.no_grad():
  for x,y,idx in loader:
   with torch.autocast('cuda',dtype=torch.bfloat16): z=model(x.cuda(non_blocking=True))
   yy.extend(y.numpy());pp.extend(torch.sigmoid(z.float()).cpu().numpy().reshape(-1));ii.extend(idx.numpy())
 return np.asarray(yy,int),np.asarray(pp,float),np.asarray(ii,int)
def train_one(model_key,stage,seed,models):
 cfg=models[model_key]; stage_col='stage1_target_geq1' if stage==1 else 'stage2_target_geq2'
 out=ROOT/f'outputs_{model_key}_stage{stage}_s{seed}_oneclick_v2_1';out.mkdir(exist_ok=True)
 complete=out/'RUN_COMPLETE.json'
 if complete.exists() and json.loads(complete.read_text()).get('decision')=='PASS': print('[SKIP COMPLETE]',model_key,stage,seed);return
 seed_all(seed); d=pd.read_csv(MANIFEST)
 sc=pick(d,['split','data_split']);pc=pick(d,['image_path','cached_path','path']);d['_path']=d[pc].astype(str)
 if stage==2:d=d[d['stage2_eligible'].astype(int)==1].copy()
 d['_y']=d[stage_col].astype(int)
 tr=d[d[sc].astype(str).str.lower().isin(['train','training'])].copy();va=d[d[sc].astype(str).str.lower().isin(['val','valid','validation'])].copy()
 train_tf,val_tf=tfs(cfg);g=torch.Generator().manual_seed(seed);wi=partial(seed_worker,base_seed=seed)
 common=dict(num_workers=cfg['workers'],pin_memory=True,persistent_workers=cfg['workers']>0,worker_init_fn=wi)
 if cfg['workers']>0: common['prefetch_factor']=2
 tl=DataLoader(DS(tr,train_tf),batch_size=cfg['batch'],shuffle=True,generator=g,**common);vl=DataLoader(DS(va,val_tf),batch_size=cfg['batch'],shuffle=False,**common)
 model=timm.create_model(cfg['model'],pretrained=True,num_classes=1,drop_path_rate=DROP).cuda();opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD);crit=nn.BCEWithLogitsLoss()
 config={'protocol':f"{cfg['tag']}_STAGE{stage}_S{seed}_ONECLICK_V2_1",'model':cfg['model'],'stage':stage,'target':stage_col,'seed':seed,'batch':cfg['batch'],'workers':cfg['workers'],'size':cfg['size'],'resize':cfg['resize'],'norm':cfg['norm'],'lr':LR,'min_lr':MIN_LR,'weight_decay':WD,'warmup':WARMUP,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'drop_path':DROP,'loss':'raw BCE','manifest_sha256':sha(MANIFEST)}
 (out/'LOCKED_CONFIG.json').write_text(json.dumps(config,indent=2))
 start=0;best=None;bad=0;hist=[];last=out/'last.pth'
 if last.exists():
  ck=torch.load(last,map_location='cpu',weights_only=False)
  if ck['config']!=config:raise RuntimeError('Resume config mismatch')
  model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['epoch']+1;best=ck['best'];bad=ck['bad'];hist=ck['history'];restore_rng(ck['rng'],g);print('[RESUME]',model_key,stage,seed,start)
 for ep in range(start,MAX_EPOCHS):
  lr=lr_at(ep)
  for pg in opt.param_groups:pg['lr']=lr
  model.train();losses=[];t0=time.time()
  for x,y,_ in tl:
   x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x).reshape(-1);loss=crit(z.float(),y)
   loss.backward();opt.step();losses.append(float(loss.detach()))
  yy,pp,ii=evaluate(model,vl);th=exact_threshold(yy,pp);mm=met(yy,pp,th);row={'epoch':ep,'train_loss':float(np.mean(losses)),'seconds':time.time()-t0,'lr':lr,**{'val_'+k:v for k,v in mm.items()}};hist.append(row);print(json.dumps({'model':model_key,'stage':stage,'seed':seed,**row}))
  improved=best is None or mm['f1']>best['f1']+1e-15 or (abs(mm['f1']-best['f1'])<=1e-15 and (mm['recall']>best['recall']+1e-15 or (abs(mm['recall']-best['recall'])<=1e-15 and th<best['threshold'])))
  if improved:
   best={**mm,'epoch':ep};bad=0;torch.save({'model':model.state_dict(),'config':config,'best':best},out/'best_f1.pth')
   pred=va.iloc[ii].copy();pred['y_true']=yy;pred['probability']=pp;pred['prediction']=(pp>=th).astype(int);pred.to_csv(out/'best_f1_validation_eligible_predictions.csv',index=False);(out/'best_f1_metrics.json').write_text(json.dumps(best,indent=2))
  else:bad+=1
  torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':ep,'best':best,'bad':bad,'history':hist,'rng':rng_state(g),'config':config},last);(out/'history.json').write_text(json.dumps(hist,indent=2))
  if bad>=PATIENCE:print('[EARLY STOP]',model_key,stage,seed);break
 del model;torch.cuda.empty_cache();model=timm.create_model(cfg['model'],pretrained=False,num_classes=1,drop_path_rate=DROP).cuda().eval();ck=torch.load(out/'best_f1.pth',map_location='cpu',weights_only=False);model.load_state_dict(ck['model'])
 full=pd.read_csv(MANIFEST);full=full[full[sc].astype(str).str.lower().isin(['val','valid','validation'])].copy();full['_path']=full[pc].astype(str);full['_y']=full[stage_col].fillna(0).astype(int)
 fl=DataLoader(DS(full,val_tf),batch_size=cfg['batch'],shuffle=False,**common);fy,fp,fi=evaluate(model,fl)
 res=full.iloc[fi][['patient_id','eye','dr_grade',sc,stage_col]].copy();res['probability']=fp;res.to_csv(out/'best_f1_full_validation_predictions.csv',index=False)
 complete.write_text(json.dumps({'decision':'PASS','best':best,'config':config,'eligible_train_n':len(tr),'eligible_val_n':len(va),'full_val_n':len(full),'best_checkpoint_sha256':sha(out/'best_f1.pth'),'full_prediction_sha256':sha(out/'best_f1_full_validation_predictions.csv')},indent=2));print('[COMPLETE]',model_key,stage,seed)
def main():
 mp.freeze_support();ap=argparse.ArgumentParser();ap.add_argument('--models',nargs='+',default=['maxvit','swinv2']);ap.add_argument('--seeds',nargs='+',type=int,default=[1234,2025]);ap.add_argument('--stages',nargs='+',type=int,default=[1,2]);ap.add_argument('--model-config');ap.add_argument('--train-one',nargs=3);a=ap.parse_args();models=load_models(a.model_config)
 if a.train_one:
  m,st,se=a.train_one;train_one(m,int(st),int(se),models);return
 for m in a.models:
  if m not in models: raise KeyError(f'Model {m} missing. Provide --model-config for ConvNeXt V2.')
  for se in a.seeds:
   for st in a.stages:
    cmd=[sys.executable,str(Path(__file__).resolve()),'--train-one',m,str(st),str(se)]
    if a.model_config:cmd+=['--model-config',a.model_config]
    subprocess.run(cmd,check=True)
 print('ALL REQUESTED MULTI-SEED TWO-STAGE JOBS COMPLETE')
if __name__=='__main__':main()
