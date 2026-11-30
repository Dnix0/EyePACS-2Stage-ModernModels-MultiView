from __future__ import annotations
from pathlib import Path
import json, hashlib, random, traceback, time
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import timm
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
RUN_DIR=ROOT/'outputs_swinv2_base_direct_s42_b16w2_v1'
CKPT=RUN_DIR/'best_f1.pth'; RUN=RUN_DIR/'RUN_COMPLETE.json'
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT=ROOT/'evaluation_swinv2_base_s42_locked_internal_v1'; OUT.mkdir(exist_ok=True)
COMPLETE=OUT/'RUN_COMPLETE_INTERNAL.json'
MODEL='swinv2_base_window12to16_192to256.ms_in22k_ft_in1k'; SEED=42; BATCH=16; WORKERS=2; INPUT=256

class DS(Dataset):
 def __init__(self,df,tf):self.df=df.reset_index(drop=True);self.tf=tf
 def __len__(self):return len(self.df)
 def __getitem__(self,i):
  r=self.df.iloc[i]; x=self.tf(Image.open(r['_path']).convert('RGB')); return x,torch.tensor([float(r['_y'])]),i

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def pick(df,names,required=True):
 for c in names:
  if c in df:return c
 if required:raise KeyError(names)
 return None
def met(y,p,t):
 q=(p>=t).astype(int); tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
 return {'n':len(y),'locked_threshold':t,'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def ece(y,p,b=15):
 e=np.linspace(0,1,b+1); z=0
 for i in range(b):
  m=(p>=e[i])&(p<(e[i+1]) if i<b-1 else p<=e[i+1])
  if m.any():z+=m.mean()*abs(y[m].mean()-p[m].mean())
 return float(z)
def worker(w):
 s=SEED+w; random.seed(s);np.random.seed(s);torch.manual_seed(s)

def main():
 report={'protocol':'SWINV2_BASE_S42_LOCKED_INTERNAL_V1','decision':'FAIL','internal_access':True,'external_access':False,'threshold_optimization_on_internal':False}
 try:
  if COMPLETE.exists():
   old=json.load(open(COMPLETE,encoding='utf-8'))
   if old.get('decision')=='PASS': print(json.dumps(old,indent=2)); print('[LOCKED] Existing completed Internal result preserved.'); return
  for f in [CKPT,RUN,MANIFEST]:
   if not f.exists():raise FileNotFoundError(f)
  rc=json.load(open(RUN,encoding='utf-8')); threshold=float(rc['best']['threshold']); best_epoch=int(rc['best']['epoch'])
  m=pd.read_csv(MANIFEST); m=m.reset_index(names='manifest_row') if 'manifest_row' not in m else m
  split=pick(m,['split','data_split']); path=pick(m,['image_path','cached_path','path']); label=pick(m,['direct_target_geq2','label_geq2','target_geq2','y_true']); grade=pick(m,['dr_grade','grade']); patient=pick(m,['patient_id']); eye=pick(m,['eye'],False); image=pick(m,['image_name'],False)
  internal_names={'internal_test','internal','test_internal'}
  d=m[m[split].astype(str).str.lower().isin(internal_names)].copy()
  if len(d)==0:raise RuntimeError('No Internal split found; available='+str(sorted(m[split].astype(str).unique())))
  d['_path']=d[path].astype(str);d['_y']=d[label].astype(int)
  if image is None:d['image_name']=d['_path'].map(lambda x:Path(x).name);image='image_name'
  tf=T.Compose([T.Resize(284,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(INPUT),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
  g=torch.Generator().manual_seed(SEED)
  ld=DataLoader(DS(d,tf),batch_size=BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2,worker_init_fn=worker,generator=g)
  model=timm.create_model(MODEL,pretrained=False,num_classes=1,drop_path_rate=.2).cuda().eval(); ck=torch.load(CKPT,map_location='cpu',weights_only=False);model.load_state_dict(ck['model'])
  y=np.empty(len(d),int);p=np.empty(len(d),float);t0=time.time()
  with torch.no_grad():
   for x,yy,idx in ld:
    with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x.cuda(non_blocking=True))
    ids=idx.numpy();y[ids]=yy.numpy().reshape(-1).astype(int);p[ids]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
  pred=(p>=threshold).astype(int)
  out=d[['manifest_row',patient,grade,image,path]].copy();out.columns=['manifest_row','patient_id','dr_grade','image_name','image_path'];out.insert(2,'eye',d[eye].astype(str).to_numpy() if eye else 'unknown');out['y_true']=y;out['probability']=p;out['prediction']=pred
  out.to_csv(OUT/'swinv2_base_s42_locked_internal_predictions.csv',index=False,float_format='%.17g')
  img=met(y,p,threshold);img['ece15']=ece(y,p,15)
  grades=[]
  for gg,s in out.groupby('dr_grade'):
   grades.append({'grade':int(gg),'n':len(s),'predicted_positive':int(s.prediction.sum()),'positive_rate_or_recall':float(s.prediction.mean()),'fn':int(len(s)-s.prediction.sum()) if int(gg)>=2 else None})
  pt=out.groupby('patient_id').agg(y_true=('y_true','max'),probability=('probability','max'));patient_met=met(pt.y_true.to_numpy(int),pt.probability.to_numpy(float),threshold)
  typ=out.groupby('patient_id').agg(positive_eyes=('y_true','sum'),probability=('probability','max'))
  sub={}
  for k,n in [(1,'unilateral_positive'),(2,'bilateral_positive')]:
   s=typ[typ.positive_eyes==k];q=s.probability.to_numpy()>=threshold;sub[n]={'n':len(s),'recall':float(q.mean()),'fn':int((~q).sum())}
  report.update(decision='PASS',locked_from_validation={'best_epoch':best_epoch,'threshold':threshold,'validation_run_sha256':sha(RUN),'checkpoint_sha256':sha(CKPT)},manifest_sha256=sha(MANIFEST),runtime_seconds=time.time()-t0,image_level=img,grade_summary=grades,patient_max=patient_met,patient_subgroups=sub,prediction_sha256=sha(OUT/'swinv2_base_s42_locked_internal_predictions.csv'),selection_rule='No Internal threshold selection; no model/config change after viewing Internal')
 except Exception as e:
  report['fatal_error']=repr(e);report['traceback']=traceback.format_exc()
 finally:
  COMPLETE.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(report,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();main()
