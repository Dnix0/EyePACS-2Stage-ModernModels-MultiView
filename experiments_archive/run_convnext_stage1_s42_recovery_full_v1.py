from __future__ import annotations
import hashlib, json, random, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from eyepacs2stage.manifest import ManifestTable
from eyepacs2stage.dataset import EyePACSTaskDataset
from eyepacs2stage.transforms import build_transforms
from eyepacs2stage.models import build_model
from eyepacs2stage.reproducibility import set_global_seed, seed_worker
from eyepacs2stage.sampling import EpochRandomSampler

MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT=ROOT/'outputs_convnext_stage1_s42_recovery_full_v1'
SEED=42; BATCH=4; WORKERS=4; MAX_EPOCHS=25; PATIENCE=10
HEAD_LR=5e-5; BACKBONE_LR=5e-6; WD=1e-4; CLIP=5.0

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def rng_state():
 return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def restore_rng(s):
 random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'].cpu().to(torch.uint8));torch.cuda.set_rng_state_all([x.cpu().to(torch.uint8) for x in s['cuda']])
def head(model):
 h=getattr(model,'head',None)
 if h is None:raise RuntimeError('head not found')
 return h
def no_decay(name,p):
 low=name.lower();return p.ndim==1 or name.endswith('.bias') or 'norm' in low or 'grn' in low or 'gamma' in low or 'beta' in low
def optimizer_for(model,phase):
 buckets={'backbone_decay':[],'backbone_no_decay':[],'head_decay':[],'head_no_decay':[]}
 for n,p in model.named_parameters():
  if not p.requires_grad:continue
  k=('head_' if n.startswith('head.') else 'backbone_')+('no_decay' if no_decay(n,p) else 'decay');buckets[k].append(p)
 groups=[];summary={}
 for k,ps in buckets.items():
  if not ps:continue
  lr=HEAD_LR if k.startswith('head_') else BACKBONE_LR;wd=0.0 if k.endswith('no_decay') else WD
  groups.append({'params':ps,'lr':lr,'weight_decay':wd,'group_name':k});summary[k]={'tensors':len(ps),'parameters':sum(p.numel() for p in ps),'lr':lr,'weight_decay':wd}
 return torch.optim.AdamW(groups),summary
def best_threshold(y,p):
 best=(0.5,-1.0)
 for t in np.linspace(.01,.99,99):
  f=f1_score(y,(p>=t).astype(np.int64),zero_division=0)
  if f>best[1]:best=(float(t),float(f))
 return best
def evaluate(model,loader,device):
 model.eval();ys=[];ps=[];loss_sum=0;n=0;crit=nn.BCEWithLogitsLoss()
 with torch.no_grad():
  for b in loader:
   x=b['image_tensor'].to(device,non_blocking=True);y=b['target'].float().view(-1).to(device)
   with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x).view(-1);loss=crit(z,y)
   if not torch.isfinite(z).all() or not torch.isfinite(loss):raise FloatingPointError('non-finite validation')
   q=torch.sigmoid(z).float().cpu().numpy();ys.extend(y.cpu().numpy());ps.extend(q);loss_sum+=float(loss)*len(y);n+=len(y)
 y=np.asarray(ys,dtype=np.int64);p=np.asarray(ps,dtype=np.float64);t,f=best_threshold(y,p)
 m={'loss':loss_sum/n,'auroc':float(roc_auc_score(y,p)),'f1':f,'threshold':t,'prob_mean':float(p.mean()),'prob_std':float(p.std()),'prob_min':float(p.min()),'prob_max':float(p.max()),'positive_prob_mean':float(p[y==1].mean()),'negative_prob_mean':float(p[y==0].mean()),'class_gap':float(p[y==1].mean()-p[y==0].mean()),'n':n}
 return m,y,p
def train_epoch(model,loader,opt,device,epoch):
 model.train();crit=nn.BCEWithLogitsLoss();total=0;n=0;skipped=0;gn=[]
 if hasattr(loader.sampler,'set_epoch'):loader.sampler.set_epoch(epoch)
 for step,b in enumerate(loader):
  x=b['image_tensor'].to(device,non_blocking=True);y=b['target'].float().view(-1).to(device);opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x).view(-1);loss=crit(z,y)
  if not torch.isfinite(z).all() or not torch.isfinite(loss):raise FloatingPointError(f'non-finite train epoch={epoch} step={step}')
  loss.backward();g=torch.nn.utils.clip_grad_norm_(model.parameters(),CLIP)
  if not torch.isfinite(g):skipped+=1;opt.zero_grad(set_to_none=True);continue
  opt.step();total+=float(loss)*len(y);n+=len(y);gn.append(float(g))
 if n==0:raise FloatingPointError('no finite updates')
 return {'loss':total/n,'samples':n,'skipped_steps':skipped,'grad_norm_mean_before_clip':float(np.mean(gn)),'grad_norm_max_before_clip':float(np.max(gn))}
def save(path,model,opt,epoch,phase,history,best,counter,groups,config):
 torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'phase':phase,'history':history,'best':best,'early_counter':counter,'optimizer_groups':groups,'config':config,'rng':rng_state()},path)
def main():
 OUT.mkdir(exist_ok=True);set_global_seed(SEED);device=torch.device('cuda')
 cfg={'protocol':'CONVNEXT_STAGE1_S42_RECOVERY_FULL_V1','model':'convnextv2_base','task':'stage1','seed':SEED,'batch_size':BATCH,'workers':WORKERS,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'warmup_epochs':1,'head_lr':HEAD_LR,'backbone_lr':BACKBONE_LR,'weight_decay':WD,'no_decay':'norm, GRN, bias, 1D','precision':'bfloat16','loss':'BCEWithLogitsLoss','grad_clip':CLIP,'manifest':str(MANIFEST),'manifest_sha256':sha256(MANIFEST),'protected_test_access':False}
 (OUT/'config_locked.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
 tt,vt=build_transforms(384);tr=EyePACSTaskDataset(ManifestTable(str(MANIFEST),'stage1','train'),tt,verify_paths=False);va=EyePACSTaskDataset(ManifestTable(str(MANIFEST),'stage1','val'),vt,verify_paths=False)
 common=dict(batch_size=BATCH,num_workers=WORKERS,pin_memory=True,worker_init_fn=seed_worker,persistent_workers=False)
 tl=DataLoader(tr,sampler=EpochRandomSampler(tr,SEED),generator=torch.Generator().manual_seed(SEED),**common);vl=DataLoader(va,shuffle=False,generator=torch.Generator().manual_seed(SEED+100000),**common)
 model=build_model('convnextv2_base',pretrained=True).to(device);history=[];best={'f1':-1.0,'epoch':-1};counter=0;start=0;phase='warmup';resume=OUT/'last.pth'
 if resume.exists():
  ck=torch.load(resume,map_location=device,weights_only=False);model.load_state_dict(ck['model']);start=int(ck['epoch'])+1;history=ck['history'];best=ck['best'];counter=int(ck['early_counter']);restore_rng(ck['rng']);phase='full';print(f'[RESUME] epoch {start}',flush=True)
 for epoch in range(start,MAX_EPOCHS):
  current='warmup' if epoch==0 else 'full'
  if current=='warmup':
   for p in model.parameters():p.requires_grad=False
   for p in head(model).parameters():p.requires_grad=True
  else:
   for p in model.parameters():p.requires_grad=True
  opt,groups=optimizer_for(model,current)
  # optimizer state is restored only when continuing the same full phase
  if resume.exists() and epoch==start and start>1:
   ck=torch.load(resume,map_location=device,weights_only=False);opt.load_state_dict(ck['optimizer'])
  t0=time.time();tm=train_epoch(model,tl,opt,device,epoch);vm,y,p=evaluate(model,vl,device);elapsed=time.time()-t0
  rec={'epoch':epoch,'phase':current,'train':tm,'validation':vm,'seconds':elapsed,'optimizer_groups':groups};history.append(rec)
  improved=vm['f1']>best['f1']+1e-12
  if improved:
   best={'f1':vm['f1'],'auroc':vm['auroc'],'threshold':vm['threshold'],'epoch':epoch};counter=0
   save(OUT/'best_f1.pth',model,opt,epoch,current,history,best,counter,groups,cfg);np.savez_compressed(OUT/'best_f1_validation_predictions.npz',y_true=y,y_prob=p);(OUT/'best_f1_metrics.json').write_text(json.dumps(vm,indent=2),encoding='utf-8')
  else:counter+=1
  save(OUT/'last.pth',model,opt,epoch,current,history,best,counter,groups,cfg);(OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
  print(f"epoch={epoch} phase={current} train_loss={tm['loss']:.6f} val_f1={vm['f1']:.6f} val_auc={vm['auroc']:.6f} t={vm['threshold']:.2f} gap={vm['class_gap']:.6f} pstd={vm['prob_std']:.6f} grad_mean={tm['grad_norm_mean_before_clip']:.3f} skipped={tm['skipped_steps']} sec={elapsed:.1f}",flush=True)
  if epoch>=1 and (vm['auroc']<0.60 or vm['class_gap']<=0 or tm['skipped_steps']>0):
   decision={'decision':'STOP_PRETRAINED_TRANSFORM_AUDIT','epoch':epoch,'metrics':vm};(OUT/'RUN_COMPLETE.json').write_text(json.dumps(decision,indent=2),encoding='utf-8');print('[STOP] stability gate failed',flush=True);return
  if epoch>=1 and counter>=PATIENCE:break
 complete={'decision':'PASS','last_epoch':history[-1]['epoch'],'best':best,'config':cfg};(OUT/'RUN_COMPLETE.json').write_text(json.dumps(complete,indent=2),encoding='utf-8');print(json.dumps(complete,indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.mkdir(exist_ok=True);(OUT/'RUN_COMPLETE.json').write_text(json.dumps({'decision':'FAIL_EXCEPTION','error':repr(e),'traceback':traceback.format_exc()},indent=2),encoding='utf-8');raise
