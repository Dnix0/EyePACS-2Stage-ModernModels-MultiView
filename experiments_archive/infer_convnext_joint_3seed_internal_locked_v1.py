from __future__ import annotations
import json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score, accuracy_score, brier_score_loss, log_loss
import timm

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
LOCK_CANDIDATES=[ROOT/'analysis_convnext_joint_b8w2_3seed_validation_v3'/'CONVNEXT_JOINT_B8W2_3SEED_THRESHOLD_LOCK.json',ROOT/'CONVNEXT_JOINT_B8W2_3SEED_THRESHOLD_LOCK.json']
OUT=ROOT/'analysis_convnext_joint_b8w2_3seed_internal_locked_v1'
CKPTS={42:ROOT/'outputs_convnext_joint_cumulative_ordinal_s42_b8w2_v2'/'best_f1.pth',1234:ROOT/'outputs_convnext_joint_cumulative_ordinal_s1234_b8w2_v3'/'best_f1.pth',2025:ROOT/'outputs_convnext_joint_cumulative_ordinal_s2025_b8w2_v3'/'best_f1.pth'}
BATCH=8; WORKERS=2; MONO_MARGIN=0.0

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def find_col(df,names):
 for c in names:
  if c in df.columns:return c
 raise KeyError(f'Missing one of {names}; available={list(df.columns)}')

def choose_internal(df):
 split=find_col(df,['split','dataset_split','set','subset'])
 vals=df[split].astype(str).str.strip().str.lower()
 accepted={'internal_test','internal test','internal','test'}
 mask=vals.isin(accepted)
 found=sorted(vals.unique().tolist())
 if not mask.any(): raise RuntimeError(f'No internal split found. split_column={split}; values={found}')
 # Reject ambiguous protected/external split values automatically.
 selected=sorted(vals[mask].unique().tolist())
 if len(selected)!=1: raise RuntimeError(f'Ambiguous internal split labels selected: {selected}')
 return df.loc[mask].copy(),split,selected[0],found

class FundusDataset(Dataset):
 def __init__(self,df):
  self.df=df.copy()
  self.path_col=find_col(self.df,['cached_path','cached_png_path','image_path','path','filepath','file_path'])
  self.tf=transforms.Compose([transforms.Resize((384,384)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
 def __len__(self):return len(self.df)
 def __getitem__(self,i):
  r=self.df.iloc[i]; p=Path(str(r[self.path_col])); p=p if p.is_absolute() else ROOT/p
  x=self.tf(Image.open(p).convert('RGB')); g=int(r['dr_grade'])
  return x,int(r['manifest_row']),str(r.get('patient_id','')),str(r.get('eye','')),g,str(r.get('image_name',p.name)),str(p)

class JointOrdinal(nn.Module):
 def __init__(self):
  super().__init__(); self.backbone=timm.create_model('convnextv2_base.fcmae_ft_in22k_in1k_384',pretrained=False,num_classes=0,global_pool='avg')
  n=self.backbone.num_features; self.head_ge1=nn.Linear(n,1); self.head_gap=nn.Linear(n,1)
 def forward(self,x):
  z=self.backbone(x); l1=self.head_ge1(z).squeeze(1); gap=F.softplus(self.head_gap(z).squeeze(1))+MONO_MARGIN; l2=l1-gap
  return torch.stack([l1,l2],1)

def get_state(obj):
 for k in ['model','model_state_dict','state_dict']:
  if isinstance(obj,dict) and k in obj:return obj[k]
 if isinstance(obj,dict) and all(torch.is_tensor(v) for v in obj.values()):return obj
 raise RuntimeError(f'Cannot locate model state. keys={list(obj) if isinstance(obj,dict) else type(obj)}')

def infer(seed,ckpt,loader,device):
 model=JointOrdinal().to(device); obj=torch.load(ckpt,map_location='cpu',weights_only=False); model.load_state_dict(get_state(obj),strict=True); model.eval(); rows=[]
 with torch.inference_mode():
  for x,mr,pid,eye,g,name,path in loader:
   x=x.to(device,non_blocking=True)
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'): logits=model(x)
   pr=torch.sigmoid(logits).float().cpu().numpy()
   for i in range(len(g)): rows.append([int(mr[i]),pid[i],eye[i],int(g[i]),name[i],path[i],int(g[i]>=1),int(g[i]>=2),float(pr[i,0]),float(pr[i,1])])
 del model; torch.cuda.empty_cache()
 return pd.DataFrame(rows,columns=['manifest_row','patient_id','eye','dr_grade','image_name','image_path','y_ge1','y_ge2',f'p_ge1_s{seed}',f'p_ge2_s{seed}'])

def metrics(y,p,t):
 pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); q=np.clip(p,1e-7,1-1e-7)
 return {'threshold':float(t),'n':int(len(y)),'accuracy':float(accuracy_score(y,pred)),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'specificity':float(tn/(tn+fp)),'f1':float(f1_score(y,pred,zero_division=0)),'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,q,labels=[0,1])),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def main():
 OUT.mkdir(exist_ok=True); lock_path=next((p for p in LOCK_CANDIDATES if p.exists()),None)
 if lock_path is None:raise FileNotFoundError('Validation threshold lock JSON not found')
 lock=json.loads(lock_path.read_text(encoding='utf-8')); t2=float(lock['t_final_raw_ge2']); t1=float(lock['t_final_raw_ge1'])
 for s,p in CKPTS.items():
  if not p.exists():raise FileNotFoundError(f'Seed{s} checkpoint missing: {p}')
 df=pd.read_csv(MANIFEST); df=df.reset_index(drop=False).rename(columns={'index':'manifest_row'}); sub,split_col,split_value,all_splits=choose_internal(df)
 if sub['manifest_row'].duplicated().any():raise RuntimeError('Duplicate manifest_row in internal split')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); loader=DataLoader(FundusDataset(sub),batch_size=BATCH,shuffle=False,num_workers=WORKERS,pin_memory=device.type=='cuda',persistent_workers=WORKERS>0)
 frames=[]; start=time.time()
 for s in [42,1234,2025]:
  print(f'Infer seed {s} ...',flush=True); x=infer(s,CKPTS[s],loader,device); x.to_csv(OUT/f'CONVNEXT_JOINT_B8W2_S{s}_INTERNAL_PREDICTIONS.csv',index=False); frames.append(x)
 keys=['manifest_row','patient_id','eye','dr_grade','image_name','image_path','y_ge1','y_ge2']; merged=frames[0]
 for i,s in enumerate([1234,2025],start=1): merged=merged.merge(frames[i],on=keys,how='inner',validate='one_to_one')
 if len(merged)!=len(sub):raise RuntimeError(f'Alignment failed: expected {len(sub)}, merged {len(merged)}')
 merged['p_ge1_mean']=merged[[f'p_ge1_s{s}' for s in [42,1234,2025]]].mean(axis=1); merged['p_ge2_mean']=merged[[f'p_ge2_s{s}' for s in [42,1234,2025]]].mean(axis=1)
 if (merged.p_ge1_mean<merged.p_ge2_mean).any():raise RuntimeError('Mean monotonicity violation')
 merged['y_pred_ge1']=(merged.p_ge1_mean>=t1).astype(int); merged['y_pred_ge2']=(merged.p_ge2_mean>=t2).astype(int)
 m1=metrics(merged.y_ge1.to_numpy(),merged.p_ge1_mean.to_numpy(),t1); m2=metrics(merged.y_ge2.to_numpy(),merged.p_ge2_mean.to_numpy(),t2)
 merged.to_csv(OUT/'CONVNEXT_JOINT_B8W2_3SEED_MEAN_INTERNAL_LOCKED.csv',index=False); pd.DataFrame([{'endpoint':'grade_ge2',**m2},{'endpoint':'grade_ge1',**m1}]).to_csv(OUT/'CONVNEXT_JOINT_B8W2_3SEED_INTERNAL_LOCKED_METRICS.csv',index=False)
 grades=[]
 for g,d in merged.groupby('dr_grade'):
  rec=float(d.loc[d.y_ge2==1,'y_pred_ge2'].mean()) if int(d.y_ge2.sum()) else None; grades.append({'dr_grade':int(g),'n':int(len(d)),'ge2_positive_n':int(d.y_ge2.sum()),'pred_positive_n':int(d.y_pred_ge2.sum()),'ge2_recall':rec})
 pd.DataFrame(grades).to_csv(OUT/'CONVNEXT_JOINT_B8W2_INTERNAL_GRADE_METRICS.csv',index=False)
 patient=merged.groupby('patient_id',as_index=False).agg(y_ge2=('y_ge2','max'),p_ge2=('p_ge2_mean','max')); pm=metrics(patient.y_ge2.to_numpy(),patient.p_ge2.to_numpy(),t2)
 audit={'decision':'INTERNAL_EVALUATED_WITH_VALIDATION_LOCK','selection_data':'validation only','internal_threshold_search':False,'split_column':split_col,'split_value':split_value,'all_manifest_splits':all_splits,'threshold_lock_path':str(lock_path),'threshold_lock_sha256':sha256(lock_path),'t_ge2':t2,'t_ge1':t1,'manifest_sha256':sha256(MANIFEST),'checkpoint_sha256':{str(s):sha256(p) for s,p in CKPTS.items()},'image_metrics_ge2':m2,'image_metrics_ge1':m1,'patient_max_metrics_ge2':pm,'elapsed_seconds':time.time()-start}
 (OUT/'CONVNEXT_JOINT_B8W2_3SEED_INTERNAL_LOCKED_AUDIT.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(audit,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
