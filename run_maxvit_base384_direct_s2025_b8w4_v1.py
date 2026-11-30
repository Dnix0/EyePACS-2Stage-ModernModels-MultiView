from pathlib import Path
import json,random,time,math,hashlib,traceback
import numpy as np,pandas as pd,torch,timm
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms as T
from sklearn.metrics import confusion_matrix,roc_auc_score,brier_score_loss,log_loss
R=Path(__file__).resolve().parent; M=R/'data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv';O=R/'outputs_maxvit_base384_direct_s2025_b8w4_v1';O.mkdir(exist_ok=True)
MODEL='maxvit_base_tf_384.in21k_ft_in1k';PROTOCOL='MAXVIT_BASE384_DIRECT_S2025_B8W4_V1';SEED=2025;SIZE=384;BATCH=8;WORKERS=4;LR=5e-5;MINLR=1e-6;WD=.05;WARM=5;MAXEP=50;PATIENCE=10;DROP=.2
class D(Dataset):
 def __init__(s,d,t):s.d=d.reset_index(drop=True);s.t=t
 def __len__(s):return len(s.d)
 def __getitem__(s,i):r=s.d.iloc[i];return s.t(Image.open(r['_p']).convert('RGB')),torch.tensor([float(r['_y'])]),i
def pick(d,a):
 for x in a:
  if x in d:return x
 raise KeyError(a)
def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
def wi(w):random.seed(SEED+w);np.random.seed(SEED+w);torch.manual_seed(SEED+w)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def lr(ep):
 if ep<WARM:return LR*(ep+1)/WARM
 q=(ep-WARM)/max(1,MAXEP-WARM-1);return MINLR+.5*(LR-MINLR)*(1+math.cos(math.pi*q))
def threshold(y,p):
 ix=np.argsort(-p,kind='mergesort');yy=y[ix];pp=p[ix];tp=np.cumsum(yy);fp=np.cumsum(1-yy);fn=y.sum()-tp;f=2*tp/np.maximum(1,2*tp+fp+fn);rec=tp/max(1,y.sum());ids=np.where(np.r_[pp[:-1]!=pp[1:],True])[0];j=sorted(ids,key=lambda i:(f[i],rec[i],-pp[i]),reverse=True)[0];return float(pp[j])
def metric(y,p,t):
 z=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,z,labels=[0,1]).ravel());return {'threshold':t,'n':len(y),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
def state(g):return {'py':random.getstate(),'np':np.random.get_state(),'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'loader':g.get_state()}
def restore(r,g):random.setstate(r['py']);np.random.set_state(r['np']);torch.set_rng_state(r['cpu'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in r['cuda']]);g.set_state(r['loader'].cpu())
def main():
 seed(SEED);d=pd.read_csv(M)
 if 'manifest_row' not in d:d=d.reset_index(names='manifest_row')
 sc=pick(d,['split','data_split']);pc=pick(d,['image_path','cached_path','path']);yc=pick(d,['direct_target_geq2','label_geq2','target_geq2','y_true']);pid=pick(d,['patient_id']);gc=pick(d,['dr_grade','grade']);ec='eye' if 'eye' in d else None;ic='image_name' if 'image_name' in d else None
 d['_p']=d[pc].astype(str);d['_y']=d[yc].astype(int);tr=d[d[sc].astype(str).str.lower().isin(['train','training'])].copy();va=d[d[sc].astype(str).str.lower().isin(['validation','val'])].copy()
 tf=T.Compose([T.RandomResizedCrop(SIZE,scale=(.8,1),ratio=(.9,1.1),interpolation=T.InterpolationMode.BICUBIC),T.RandomHorizontalFlip(),T.RandAugment(2,9),T.ToTensor(),T.RandomErasing(p=.25),T.Normalize((.5,.5,.5),(.5,.5,.5))]);vf=T.Compose([T.Resize(424,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(SIZE),T.ToTensor(),T.Normalize((.5,.5,.5),(.5,.5,.5))])
 g=torch.Generator().manual_seed(SEED);tl=DataLoader(D(tr,tf),BATCH,shuffle=True,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2,worker_init_fn=wi,generator=g);vl=DataLoader(D(va,vf),BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,persistent_workers=True,prefetch_factor=2)
 mod=timm.create_model(MODEL,pretrained=True,num_classes=1,drop_path_rate=DROP).cuda();opt=torch.optim.AdamW(mod.parameters(),lr=LR,weight_decay=WD)
 cfg={'protocol':PROTOCOL,'model':MODEL,'seed':SEED,'batch_size':BATCH,'workers':WORKERS,'input_size':SIZE,'precision':'bfloat16','optimizer':'AdamW','lr':LR,'min_lr':MINLR,'weight_decay':WD,'warmup_epochs':WARM,'max_epochs':MAXEP,'patience':PATIENCE,'drop_path':DROP,'loss':'BCEWithLogitsLoss raw binary targets','augmentation':'RandomResizedCrop + HFlip + RandAugment(2,9) + RandomErasing0.25','normalization':'mean/std 0.5','threshold_policy':'exact_unique_F1_then_recall_then_lower_threshold','manifest_sha256':sha(M),'primary_split':'validation','protected_internal_access':False,'protected_external_access':False}
 st=0;best=None;cnt=0;hist=[];last=O/'last.pth'
 if last.exists():
  c=torch.load(last,map_location='cpu',weights_only=False)
  if c['config']!=cfg:raise RuntimeError('Resume config mismatch')
  mod.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);st=c['epoch']+1;best=c['best'];cnt=c['counter'];hist=c['history'];restore(c['rng'],g);print('[RESUME] epoch',st)
 for ep in range(st,MAXEP):
  L=lr(ep)
  for x in opt.param_groups:x['lr']=L
  mod.train();tot=n=0;t0=time.time()
  for x,y,_ in tl:
   x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):z=mod(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),y)
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   loss.backward();opt.step();tot+=float(loss)*len(x);n+=len(x)
  mod.eval();ys=np.empty(len(va),int);ps=np.empty(len(va),float)
  with torch.no_grad():
   for x,y,i in vl:
    with torch.autocast('cuda',dtype=torch.bfloat16):z=mod(x.cuda(non_blocking=True))
    ii=i.numpy();ys[ii]=y.numpy().reshape(-1).astype(int);ps[ii]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
  th=threshold(ys,ps);mm=metric(ys,ps,th);row={'epoch':ep,'train_loss':tot/n,'seconds':time.time()-t0,'lr':L,**{'val_'+k:v for k,v in mm.items()}};hist.append(row);print(json.dumps(row))
  if best is None or mm['f1']>best['f1']+1e-12:
   best={**mm,'epoch':ep};cnt=0;torch.save({'model':mod.state_dict(),'epoch':ep,'best':best,'config':cfg},O/'best_f1.pth');q=va[['manifest_row',pid,gc,pc]].copy();q.columns=['manifest_row','patient_id','dr_grade','image_path'];q.insert(2,'eye',va[ec].astype(str).to_numpy() if ec else 'unknown');q.insert(4,'image_name',va[ic].astype(str).to_numpy() if ic else va['_p'].map(lambda p:Path(p).name).to_numpy());q['y_true']=ys;q['probability']=ps;q['prediction']=(ps>=th).astype(int);q.to_csv(O/'best_f1_validation_predictions.csv',index=False,float_format='%.17g');(O/'best_f1_metrics.json').write_text(json.dumps(best,indent=2))
  else:cnt+=1
  torch.save({'model':mod.state_dict(),'optimizer':opt.state_dict(),'epoch':ep,'best':best,'counter':cnt,'history':hist,'rng':state(g),'config':cfg},last);(O/'history.json').write_text(json.dumps(hist,indent=2))
  if cnt>=PATIENCE:print('[EARLY STOP]');break
 done={'decision':'PASS','last_epoch':hist[-1]['epoch'],'best':best,'config':cfg};(O/'RUN_COMPLETE.json').write_text(json.dumps(done,indent=2));print(json.dumps(done,indent=2));print('MaxViT Base 384 Direct Seed42 completed.')
if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support()
 try:main()
 except Exception:(O/'FATAL_ERROR.txt').write_text(traceback.format_exc());raise
