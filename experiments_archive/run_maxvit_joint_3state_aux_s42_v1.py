from __future__ import annotations
import hashlib, json, math, random, time, multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import timm
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss, precision_recall_fscore_support, balanced_accuracy_score, cohen_kappa_score

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT=ROOT/'outputs_maxvit_joint_3state_aux_s42_b8w4_v1'; OUT.mkdir(exist_ok=True)
MODEL='maxvit_base_tf_384.in21k_ft_in1k'; PROTOCOL='MAXVIT_JOINT_3STATE_AUX_S42_B8W4_V1'
SEED=42; SIZE=384; BATCH=8; WORKERS=4; LR=5e-5; MINLR=1e-6; WD=.05; WARM=5; MAXEP=50; PATIENCE=10; DROP=.2

class FundusDS(Dataset):
 def __init__(self,d,tf): self.d=d.reset_index(drop=True); self.tf=tf
 def __len__(self): return len(self.d)
 def __getitem__(self,i):
  r=self.d.iloc[i]; x=self.tf(Image.open(r['_path']).convert('RGB'))
  yord=torch.tensor([r['_y1'],r['_y2']],dtype=torch.float32)
  y3=torch.tensor(r['_y3'],dtype=torch.long)
  return x,yord,y3,i

class JointOrdinalAux(nn.Module):
 def __init__(self):
  super().__init__()
  self.backbone=timm.create_model(MODEL,pretrained=True,num_classes=0,global_pool='avg',drop_path_rate=DROP)
  n=self.backbone.num_features
  self.head_ge1=nn.Linear(n,1); self.head_gap=nn.Linear(n,1); self.head_3state=nn.Linear(n,3)
 def forward(self,x):
  z=self.backbone(x)
  l1=self.head_ge1(z).squeeze(1)
  l2=l1-F.softplus(self.head_gap(z).squeeze(1))
  return torch.stack([l1,l2],1), self.head_3state(z)

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
def seed_all(s):
 random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
 torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
def worker_init(w): random.seed(SEED+w); np.random.seed(SEED+w); torch.manual_seed(SEED+w)
def rng_state(g): return {'py':random.getstate(),'np':np.random.get_state(),'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'loader':g.get_state()}
def restore_rng(r,g):
 random.setstate(r['py']); np.random.set_state(r['np']); torch.set_rng_state(r['cpu'].cpu().to(torch.uint8))
 torch.cuda.set_rng_state_all([x.cpu().to(torch.uint8) for x in r['cuda']]); g.set_state(r['loader'].cpu().to(torch.uint8))
def exact_f1_threshold(y,p):
 o=np.argsort(-p,kind='mergesort'); yy=y[o]; pp=p[o]; tp=np.cumsum(yy); fp=np.cumsum(1-yy); fn=y.sum()-tp
 f=2*tp/np.maximum(1,2*tp+fp+fn); rec=tp/max(1,y.sum()); ids=np.where(np.r_[pp[:-1]!=pp[1:],True])[0]
 j=sorted(ids,key=lambda i:(f[i],rec[i],-pp[i]),reverse=True)[0]; return float(pp[j])
def binary_metrics(y,p,t):
 q=(p>=t).astype(int); tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
 return {'threshold':t,'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn),'specificity':tn/(tn+fp),'f1':2*tp/(2*tp+fp+fn),'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def three_metrics(y,q):
 cm=confusion_matrix(y,q,labels=[0,1,2]); pr,rc,f1,sup=precision_recall_fscore_support(y,q,labels=[0,1,2],zero_division=0)
 return {'confusion_matrix':cm.tolist(),'class_metrics':{str(i):{'precision':float(pr[i]),'recall':float(rc[i]),'f1':float(f1[i]),'support':int(sup[i])} for i in range(3)},'accuracy':float((y==q).mean()),'balanced_accuracy':float(balanced_accuracy_score(y,q)),'macro_f1':float(f1.mean()),'quadratic_weighted_kappa':float(cohen_kappa_score(y,q,weights='quadratic')),'ordinal_mae':float(np.abs(y-q).mean()),'two_step_errors':int((np.abs(y-q)==2).sum())}
def lr_at(ep):
 if ep<WARM: return LR*(ep+1)/WARM
 q=(ep-WARM)/max(1,MAXEP-WARM-1); return MINLR+.5*(LR-MINLR)*(1+math.cos(math.pi*q))
def evaluate(mod,loader):
 mod.eval(); ys=[]; y3s=[]; ps=[]; a3=[]; idxs=[]; sums={'ge1':0.,'ge2':0.,'ce3':0.}; n=0; viol=0
 with torch.no_grad():
  for x,y,y3,idx in loader:
   x=x.cuda(non_blocking=True); y=y.cuda(non_blocking=True); y3=y3.cuda(non_blocking=True)
   with torch.autocast('cuda',dtype=torch.bfloat16): zo,z3=mod(x)
   zf=zo.float(); z3f=z3.float(); b=len(y)
   sums['ge1']+=F.binary_cross_entropy_with_logits(zf[:,0],y[:,0],reduction='sum').item()
   sums['ge2']+=F.binary_cross_entropy_with_logits(zf[:,1],y[:,1],reduction='sum').item()
   sums['ce3']+=F.cross_entropy(z3f,y3,reduction='sum').item(); n+=b
   p=torch.sigmoid(zf); viol+=int((p[:,1]>p[:,0]+1e-7).sum().item())
   ys.append(y.cpu().numpy()); y3s.append(y3.cpu().numpy()); ps.append(p.cpu().numpy()); a3.append(torch.softmax(z3f,1).cpu().numpy()); idxs.extend(idx.numpy())
 Y=np.concatenate(ys); Y3=np.concatenate(y3s).astype(int); P=np.concatenate(ps); A=np.concatenate(a3); Q3=A.argmax(1)
 out={}
 for j,name in [(0,'ge1'),(1,'ge2')]:
  t=exact_f1_threshold(Y[:,j].astype(int),P[:,j]); out[name]=binary_metrics(Y[:,j].astype(int),P[:,j],t)
 out['aux_3state']=three_metrics(Y3,Q3); out['loss']={'ge1':sums['ge1']/n,'ge2':sums['ge2']/n,'ce3':sums['ce3']/n,'total':sum(sums.values())/n}
 out.update(monotonic_violations=viol,p1_mean=float(P[:,0].mean()),p2_mean=float(P[:,1].mean()))
 return out,Y,Y3,P,A,np.asarray(idxs)
def main():
 seed_all(SEED); d=pd.read_csv(MANIFEST); d['_path']=d.image_path.astype(str); d['_y1']=d.stage1_target_geq1.astype(float); d['_y2']=d.direct_target_geq2.astype(float); d['_y3']=np.where(d.dr_grade>=2,2,np.where(d.dr_grade==1,1,0)).astype(int)
 tr=d[d.split.str.lower().isin(['train','training'])].copy(); va=d[d.split.str.lower().isin(['val','valid','validation'])].copy()
 tf=T.Compose([T.RandomResizedCrop(SIZE,scale=(.8,1),ratio=(.9,1.1),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.RandAugment(2,9),T.ToTensor(),T.RandomErasing(p=.25,value='random'),T.Normalize((.5,.5,.5),(.5,.5,.5))])
 vf=T.Compose([T.Resize(424,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(SIZE),T.ToTensor(),T.Normalize((.5,.5,.5),(.5,.5,.5))])
 g=torch.Generator().manual_seed(SEED)
 tl=DataLoader(FundusDS(tr,tf),BATCH,shuffle=True,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2,worker_init_fn=worker_init,generator=g)
 vl=DataLoader(FundusDS(va,vf),BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2)
 mod=JointOrdinalAux().cuda(); opt=torch.optim.AdamW(mod.parameters(),lr=LR,weight_decay=WD)
 cfg={'protocol':PROTOCOL,'model':MODEL,'task':'joint_cumulative_ordinal_plus_explicit_3state_aux','seed':SEED,'batch_size':BATCH,'workers':WORKERS,'input_size':SIZE,'precision':'bfloat16','optimizer':'AdamW','lr':LR,'min_lr':MINLR,'weight_decay':WD,'warmup_epochs':WARM,'max_epochs':MAXEP,'patience':PATIENCE,'drop_path':DROP,'loss':'BCE(ge1)+BCE(ge2)+CE(3state), weights 1:1:1; monotonic l2=l1-softplus(gap)','augmentation':'RandomResizedCrop + HFlip + RandAugment(2,9) + RandomErasing0.25','normalization':'mean/std 0.5','threshold_policy':'exact_unique_F1_then_recall_then_lower_threshold','manifest_sha256':sha(MANIFEST),'primary_checkpoint':'validation_ge2_f1','protected_internal_access':False,'protected_external_access':False,'forbidden_search':['lambda','threshold grid','loss weight','multiple methods']}
 start=0; best={'ge2_f1':-1.,'epoch':-1}; counter=0; hist=[]; last=OUT/'last.pth'
 if last.exists():
  ck=torch.load(last,map_location='cpu',weights_only=False)
  if ck['config']!=cfg: raise RuntimeError('Resume config mismatch')
  mod.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); start=ck['epoch']+1; best=ck['best']; counter=ck['counter']; hist=ck['history']; restore_rng(ck['rng'],g); print('[RESUME] epoch',start,flush=True)
 for ep in range(start,MAXEP):
  lr=lr_at(ep)
  for pg in opt.param_groups: pg['lr']=lr
  mod.train(); sums={'ge1':0.,'ge2':0.,'ce3':0.}; n=0; t0=time.time()
  for x,y,y3,_ in tl:
   x=x.cuda(non_blocking=True); y=y.cuda(non_blocking=True); y3=y3.cuda(non_blocking=True); opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    zo,z3=mod(x); l1=F.binary_cross_entropy_with_logits(zo[:,0].float(),y[:,0]); l2=F.binary_cross_entropy_with_logits(zo[:,1].float(),y[:,1]); l3=F.cross_entropy(z3.float(),y3); loss=l1+l2+l3
   loss.backward(); opt.step(); b=len(y); sums['ge1']+=l1.item()*b; sums['ge2']+=l2.item()*b; sums['ce3']+=l3.item()*b; n+=b
  vm,Y,Y3,P,A,I=evaluate(mod,vl); rec={'epoch':ep,'train_loss':{k:v/max(n,1) for k,v in sums.items()}|{'total':sum(sums.values())/max(n,1)},'seconds':time.time()-t0,'lr':lr,'validation':vm}; hist.append(rec); print(json.dumps(rec),flush=True)
  cur=vm['ge2']; improved=(cur['f1']>best['ge2_f1']+1e-15) or (abs(cur['f1']-best['ge2_f1'])<=1e-15 and (cur['recall']>best.get('ge2_recall',-1)+1e-15 or (abs(cur['recall']-best.get('ge2_recall',-1))<=1e-15 and cur['threshold']<best.get('ge2_threshold',2))))
  if improved:
   best={'epoch':ep,'ge2_f1':cur['f1'],'ge2_auroc':cur['auroc'],'ge2_recall':cur['recall'],'ge2_threshold':cur['threshold'],'ge1_f1':vm['ge1']['f1'],'ge1_auroc':vm['ge1']['auroc'],'ge1_threshold':vm['ge1']['threshold'],'aux_grade1_f1':vm['aux_3state']['class_metrics']['1']['f1'],'aux_grade1_recall':vm['aux_3state']['class_metrics']['1']['recall'],'aux_macro_f1':vm['aux_3state']['macro_f1'],'aux_qwk':vm['aux_3state']['quadratic_weighted_kappa'],'monotonic_violations':vm['monotonic_violations']}; counter=0
   torch.save({'model':mod.state_dict(),'config':cfg,'best':best},OUT/'best_f1.pth')
   rows=va.iloc[I][['patient_id','eye','dr_grade','image_path']].copy(); rows['y_ge1']=Y[:,0].astype(int); rows['y_ge2']=Y[:,1].astype(int); rows['y_3state']=Y3; rows['p_ge1']=P[:,0]; rows['p_ge2']=P[:,1]; rows['p_aux_g0']=A[:,0]; rows['p_aux_g1']=A[:,1]; rows['p_aux_g2plus']=A[:,2]; rows['pred_aux_3state']=A.argmax(1); rows.to_csv(OUT/'best_f1_validation_predictions.csv',index=False,float_format='%.10g')
   (OUT/'best_f1_metrics.json').write_text(json.dumps({'best':best,'validation':vm},indent=2))
  else: counter+=1
  torch.save({'model':mod.state_dict(),'optimizer':opt.state_dict(),'epoch':ep,'best':best,'counter':counter,'history':hist,'rng':rng_state(g),'config':cfg},last); (OUT/'history.json').write_text(json.dumps(hist,indent=2))
  if counter>=PATIENCE: print('[EARLY STOP]',flush=True); break
 final={'decision':'PASS','best':best,'config':cfg}; (OUT/'RUN_COMPLETE.json').write_text(json.dumps(final,indent=2)); print(json.dumps(final,indent=2))
if __name__=='__main__': mp.freeze_support(); main()
