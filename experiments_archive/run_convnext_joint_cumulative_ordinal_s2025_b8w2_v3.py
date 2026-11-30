from __future__ import annotations
import os, json, time, random, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import roc_auc_score, confusion_matrix
import timm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs_convnext_joint_cumulative_ordinal_s2025_b8w2_v3'
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
SEED=2025; BATCH=8; WORKERS=2; MAX_EPOCHS=25; PATIENCE=10; WARMUP_EPOCHS=1
HEAD_LR=5e-5; BACKBONE_LR=5e-6; WD=1e-4; MONO_MARGIN=0.0
PROTOCOL='CONVNEXT_JOINT_CUMULATIVE_ORDINAL_S2025_B8W2_V3'

def seed_all(s):
 random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
 torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def worker_init(wid):
 s=(SEED+wid)%2**32; random.seed(s); np.random.seed(s)

def rng_state():
 return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}

def restore_rng(s):
 random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'].cpu().to(torch.uint8))
 if torch.cuda.is_available(): torch.cuda.set_rng_state_all([x.cpu().to(torch.uint8) for x in s['cuda']])

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def find_col(df,names):
 for x in names:
  if x in df.columns: return x
 raise KeyError(f'None of columns found: {names}; available={list(df.columns)}')

class FundusDataset(Dataset):
 def __init__(self,df,train):
  self.df=df.reset_index(drop=False).rename(columns={'index':'manifest_row'})
  self.path_col=find_col(self.df,['cached_path','cached_png_path','image_path','path','filepath','file_path'])
  if train:
   self.tf=transforms.Compose([transforms.Resize((384,384)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(10),transforms.ColorJitter(.1,.1,.1,.05),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
  else:
   self.tf=transforms.Compose([transforms.Resize((384,384)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
 def __len__(self): return len(self.df)
 def __getitem__(self,i):
  r=self.df.iloc[i]; p=Path(str(r[self.path_col])); p=p if p.is_absolute() else ROOT/p
  x=self.tf(Image.open(p).convert('RGB')); g=int(r['dr_grade'])
  y=torch.tensor([float(g>=1),float(g>=2)],dtype=torch.float32)
  return x,y,int(r['manifest_row']),str(r.get('patient_id','')),str(r.get('eye','')),g,str(r.get('image_name',p.name)),str(p)

class JointOrdinal(nn.Module):
 def __init__(self):
  super().__init__(); self.backbone=timm.create_model('convnextv2_base.fcmae_ft_in22k_in1k_384',pretrained=True,num_classes=0,global_pool='avg')
  n=self.backbone.num_features; self.head_ge1=nn.Linear(n,1); self.head_gap=nn.Linear(n,1)
 def forward(self,x):
  z=self.backbone(x); l1=self.head_ge1(z).squeeze(1); gap=F.softplus(self.head_gap(z).squeeze(1))+MONO_MARGIN; l2=l1-gap
  return torch.stack([l1,l2],dim=1)

def f1_threshold(y,p,tol=1e-12):
 # Locked rule: maximize F1; if tied within tol, maximize Recall; if still tied, use lower threshold.
 best_f=-1.0; best_recall=-1.0; best_t=0.5
 for t in np.unique(p):
  pr=p>=t; tp=np.sum((pr==1)&(y==1)); fp=np.sum((pr==1)&(y==0)); fn=np.sum((pr==0)&(y==1))
  den=2*tp+fp+fn; f=2*tp/den if den else 0.0; recall=tp/(tp+fn) if tp+fn else 0.0
  better=(f>best_f+tol) or (abs(f-best_f)<=tol and recall>best_recall+tol) or (abs(f-best_f)<=tol and abs(recall-best_recall)<=tol and float(t)<best_t)
  if better: best_f=float(f); best_recall=float(recall); best_t=float(t)
 return best_f,best_t

def metric(y,p,t):
 pr=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pr,labels=[0,1]).ravel()
 return {'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'accuracy':float((tn+tp)/len(y)),'precision':float(tp/(tp+fp)) if tp+fp else 0.,'recall':float(tp/(tp+fn)) if tp+fn else 0.,'specificity':float(tn/(tn+fp)) if tn+fp else 0.,'f1':float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.,'auroc':float(roc_auc_score(y,p))}

def optimizer_for(model,phase):
 for p in model.backbone.parameters(): p.requires_grad=(phase=='full')
 groups=[]
 head=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.')]
 if head: groups.append({'params':head,'lr':HEAD_LR,'weight_decay':WD,'name':'head'})
 if phase=='full':
  decay=[]; nodecay=[]
  for n,p in model.backbone.named_parameters():
   (nodecay if p.ndim==1 or n.endswith('.bias') or 'norm' in n.lower() or 'grn' in n.lower() else decay).append(p)
  if decay: groups.append({'params':decay,'lr':BACKBONE_LR,'weight_decay':WD,'name':'backbone_decay'})
  if nodecay: groups.append({'params':nodecay,'lr':BACKBONE_LR,'weight_decay':0.,'name':'backbone_no_decay'})
 return torch.optim.AdamW(groups),[{k:v for k,v in g.items() if k!='params'}|{'n':sum(x.numel() for x in g['params'])} for g in groups]

def evaluate(model,loader,device):
 model.eval(); ys=[]; ps=[]; rows=[]; loss_sum=0.; n=0
 with torch.no_grad():
  for x,y,mr,pid,eye,g,name,path in loader:
   x=x.to(device); y=y.to(device); logits=model(x); loss=F.binary_cross_entropy_with_logits(logits,y,reduction='sum'); loss_sum+=loss.item(); n+=len(y)
   prob=torch.sigmoid(logits).float().cpu().numpy(); yy=y.cpu().numpy(); ys.append(yy); ps.append(prob)
   for j in range(len(y)): rows.append((int(mr[j]),pid[j],eye[j],int(g[j]),name[j],path[j],*yy[j].tolist(),*prob[j].tolist()))
 Y=np.concatenate(ys); P=np.concatenate(ps); f1_1,t1=f1_threshold(Y[:,0],P[:,0]); f1_2,t2=f1_threshold(Y[:,1],P[:,1])
 m1=metric(Y[:,0],P[:,0],t1); m2=metric(Y[:,1],P[:,1],t2); violations=int(np.sum(P[:,1]>P[:,0]+1e-7))
 return {'loss':loss_sum/(2*n),'ge1':m1|{'threshold':t1},'ge2':m2|{'threshold':t2},'monotonic_violations':violations,'p1_mean':float(P[:,0].mean()),'p2_mean':float(P[:,1].mean()),'p1_std':float(P[:,0].std()),'p2_std':float(P[:,1].std())},rows

def save_ckpt(path,model,opt,epoch,phase,history,best,counter,groups,config,train_generator):
 torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'phase':phase,'history':history,'best':best,'early_counter':counter,'optimizer_groups':groups,'config':config,'rng':rng_state(),'loader_generator_state':train_generator.get_state()},path)

def main():
 OUT.mkdir(exist_ok=True); seed_all(SEED); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 df=pd.read_csv(MANIFEST); split_col=find_col(df,['split','patient_split','set'])
 train_df=df[df[split_col].astype(str).str.lower().isin(['train','training'])].copy(); val_df=df[df[split_col].astype(str).str.lower().isin(['val','valid','validation'])].copy()
 if not len(train_df) or not len(val_df): raise ValueError(f'Bad split values: {df[split_col].value_counts().to_dict()}')
 train=FundusDataset(train_df,True); val=FundusDataset(val_df,False)
 gen=torch.Generator().manual_seed(SEED)
 tl=DataLoader(train,batch_size=BATCH,shuffle=True,num_workers=WORKERS,pin_memory=True,worker_init_fn=worker_init,generator=gen,persistent_workers=WORKERS>0)
 vl=DataLoader(val,batch_size=BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,worker_init_fn=worker_init,persistent_workers=WORKERS>0)
 model=JointOrdinal().to(device); history=[]; best={'ge2_f1':-1.,'epoch':-1}; counter=0; start=0; resume=OUT/'last.pth'
 if resume.exists():
  ck=torch.load(resume,map_location=device,weights_only=False); model.load_state_dict(ck['model']); history=ck['history']; best=ck['best']; counter=int(ck['early_counter']); start=int(ck['epoch'])+1; restore_rng(ck['rng'])
  if 'loader_generator_state' in ck: gen.set_state(ck['loader_generator_state'].cpu().to(torch.uint8))
  else: print('[RESUME WARNING] loader_generator_state missing; practical resume only',flush=True)
  print(f'[RESUME] epoch {start}',flush=True)
 config={'protocol':PROTOCOL,'model':'convnextv2_base','task':'joint_cumulative_ordinal','seed':SEED,'batch_size':BATCH,'workers':WORKERS,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'warmup_epochs':WARMUP_EPOCHS,'head_lr':HEAD_LR,'backbone_lr':BACKBONE_LR,'weight_decay':WD,'precision':'bfloat16','loss':'BCE(head_ge1)+BCE(head_ge2), monotonic by parameterization','manifest':str(MANIFEST),'manifest_sha256':sha256(MANIFEST),'protected_test_access':False,'lr_scheduler':'not_used','grad_scaler':'not_applicable_bf16','threshold_policy':'exact_unique_F1_then_recall_then_lower_threshold','threshold_tie_tolerance':1e-12,'loader_generator_checkpointed':True}
 for epoch in range(start,MAX_EPOCHS):
  phase='warmup' if epoch<WARMUP_EPOCHS else 'full'; opt,groups=optimizer_for(model,phase)
  if resume.exists() and epoch==start:
   ck=torch.load(resume,map_location=device,weights_only=False)
   if ck.get('phase')==phase:
    try: opt.load_state_dict(ck['optimizer'])
    except Exception as e: print('[WARN] optimizer restore skipped',repr(e),flush=True)
  model.train(); total=0.; n=0; skipped=0; t0=time.time()
  for x,y,*_ in tl:
   x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
    logits=model(x); loss=F.binary_cross_entropy_with_logits(logits,y)
   if not torch.isfinite(loss): skipped+=1; continue
   loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step(); total+=loss.item()*len(y); n+=len(y)
  vm,rows=evaluate(model,vl,device); elapsed=time.time()-t0
  rec={'epoch':epoch,'phase':phase,'train_loss':total/max(n,1),'validation':vm,'seconds':elapsed,'skipped':skipped,'optimizer_groups':groups}; history.append(rec)
  improved=vm['ge2']['f1']>best['ge2_f1']
  if improved:
   best={'ge2_f1':vm['ge2']['f1'],'ge2_auroc':vm['ge2']['auroc'],'ge2_threshold':vm['ge2']['threshold'],'ge1_f1':vm['ge1']['f1'],'ge1_auroc':vm['ge1']['auroc'],'ge1_threshold':vm['ge1']['threshold'],'epoch':epoch,'monotonic_violations':vm['monotonic_violations']}; counter=0
  else: counter+=1
  save_ckpt(OUT/'last.pth',model,opt,epoch,phase,history,best,counter,groups,config,gen)
  (OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
  if improved:
   save_ckpt(OUT/'best_f1.pth',model,opt,epoch,phase,history,best,counter,groups,config,gen)
   cols=['manifest_row','patient_id','eye','dr_grade','image_name','image_path','y_ge1','y_ge2','p_ge1','p_ge2']; pd.DataFrame(rows,columns=cols).to_csv(OUT/'best_f1_validation_predictions.csv',index=False)
   (OUT/'best_f1_metrics.json').write_text(json.dumps({'epoch':epoch,'metrics':vm,'best':best,'config':config},indent=2),encoding='utf-8')
  print(f"epoch={epoch} phase={phase} train_loss={total/max(n,1):.6f} ge2_f1={vm['ge2']['f1']:.6f} ge2_auc={vm['ge2']['auroc']:.6f} t2={vm['ge2']['threshold']:.6f} ge1_f1={vm['ge1']['f1']:.6f} mono_viol={vm['monotonic_violations']} sec={elapsed:.1f}",flush=True)
  if counter>=PATIENCE: break
 last=history[-1]['epoch']; result={'decision':'PASS','last_epoch':last,'best':best,'config':config}; (OUT/'RUN_COMPLETE.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
