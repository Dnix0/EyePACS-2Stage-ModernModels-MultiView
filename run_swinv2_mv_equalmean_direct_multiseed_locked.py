from __future__ import annotations
from pathlib import Path
import argparse, hashlib, json, math, random, time, os, shutil
from functools import partial
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
import timm
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss, recall_score

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'data' / 'manifests' / 'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT_BASE = 'outputs_swinv2_mv_equalmean_direct'
MODEL_NAME = 'swinv2_base_window12to16_192to256.ms_in22k_ft_in1k'
PROTOCOL_BASE = 'SWINV2_MV5_EQUALMEAN_DIRECT'
# Direct (Grade 0-1 vs Grade 2-4) multi-seed extension of the seed-42 MV Direct run
# (outputs_swinv2_mv_equalmean_direct_s42_v2opt_b4w4a4_batched). Training recipe is identical to
# run_swinv2_mv_equalmean_twostage_multiseed_locked.py; only the target is direct_target_geq2 on the full train/val sets.
TARGET_BY_TASK = {'direct':'direct_target_geq2','stage1':'stage1_target_geq1','stage2':'stage2_target_geq2'}
INPUT=256; VIEWS=5; CROP_FRACTION=0.65
BATCH=2; ACCUM_STEPS=8; WORKERS=4
MAX_EPOCHS=50; PATIENCE=10; LR=5e-5; MIN_LR=1e-6; WARMUP=5; WD=0.05; DROP_PATH=0.2
MEAN=(0.485,0.456,0.406); STD=(0.229,0.224,0.225)

def sha256(path: Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def seed_worker(worker_id, run_seed):
    s=(run_seed+worker_id)%2**32; random.seed(s); np.random.seed(s); torch.manual_seed(s)

def make_crops(image, fraction=0.65):
    w,h=image.size; cw=max(1,int(round(w*fraction))); ch=max(1,int(round(h*fraction)))
    boxes=[(0,0,cw,ch),(w-cw,0,w,ch),(0,h-ch,cw,h),(w-cw,h-ch,w,h)]
    return [image.crop(b) for b in boxes]

def bengraham_like(image):
    # Independent implementation of the previously used Ben-Graham-like local preprocessing.
    # Keeps this runner self-contained and does not import third-party project code.
    import cv2
    a=np.asarray(image.convert('RGB'))
    b=cv2.cvtColor(a,cv2.COLOR_RGB2LAB); l,aa,bb=cv2.split(b)
    clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)); l=clahe.apply(l)
    return Image.fromarray(cv2.cvtColor(cv2.merge((l,aa,bb)),cv2.COLOR_LAB2RGB))

class SharedViewTransform:
    def __init__(self, train): self.train=train
    def __call__(self, views):
        if self.train:
            do_h=random.random()<0.5; do_v=random.random()<0.5; angle=random.uniform(-10,10)
            bright=random.uniform(0.9,1.1); contrast=random.uniform(0.9,1.1)
        out=[]
        for im in views:
            im=TF.resize(im,[INPUT,INPUT],interpolation=InterpolationMode.BICUBIC)
            if self.train:
                if do_h: im=TF.hflip(im)
                if do_v: im=TF.vflip(im)
                im=TF.rotate(im,angle,interpolation=InterpolationMode.BILINEAR)
                im=ImageEnhance.Brightness(im).enhance(bright)
                im=ImageEnhance.Contrast(im).enhance(contrast)
            x=TF.to_tensor(im); x=TF.normalize(x,MEAN,STD); out.append(x)
        x=torch.stack(out)
        if tuple(x.shape)!=(VIEWS,3,INPUT,INPUT): raise RuntimeError(f'bad view shape {tuple(x.shape)}')
        return x

class MultiViewDataset(Dataset):
    def __init__(self, df, train, task, cache_dir=None):
        self.df=df.reset_index(drop=True); self.tf=SharedViewTransform(train); self.task=task; self.cache_dir=Path(cache_dir) if cache_dir else None
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r=self.df.iloc[i]; gp=Path(str(r['image_path'])); npth=Path(str(r['original_image_path']))
        if not gp.exists(): raise FileNotFoundError(gp)
        if not npth.exists(): raise FileNotFoundError(npth)
        with Image.open(gp) as z: global_im=z.convert('RGB').copy()
        cp=(self.cache_dir / f"{str(r['image'])}.png") if self.cache_dir else None
        if cp is None or not cp.is_file():
            raise FileNotFoundError(f'Required D-drive CLAHE cache missing: {cp}')
        with Image.open(cp) as z: native=z.convert('RGB').copy()
        views=[global_im]+make_crops(native,CROP_FRACTION)
        target_col=TARGET_BY_TASK[self.task]
        return self.tf(views), torch.tensor([float(r[target_col])],dtype=torch.float32), i

class SwinMVEqualMean(nn.Module):
    def __init__(self, forward_mode='batched'):
        super().__init__(); self.forward_mode=forward_mode
        self.encoder=timm.create_model(MODEL_NAME,pretrained=True,num_classes=0,drop_path_rate=DROP_PATH)
        self.feature_dim=int(self.encoder.num_features)
        self.classifier=nn.Linear(self.feature_dim,1)
    def forward(self, views):
        if self.forward_mode=='batched':
            b,v,c,h,w=views.shape
            stack=self.encoder(views.reshape(b*v,c,h,w)).reshape(b,v,-1).float()
        else:
            feats=[self.encoder(views[:,i]) for i in range(views.shape[1])]
            stack=torch.stack(feats,dim=1).float()
        fused=stack.mean(dim=1)
        return self.classifier(fused), stack

def exact_threshold(y,p):
    order=np.argsort(-p,kind='mergesort'); ys=y[order]; ps=p[order]
    tp=np.cumsum(ys); fp=np.cumsum(1-ys); pos=ys.sum(); fn=pos-tp
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp,dtype=float),where=(2*tp+fp+fn)>0)
    rec=np.divide(tp,pos,out=np.zeros_like(tp,dtype=float),where=pos>0)
    ends=np.r_[ps[1:]!=ps[:-1],True]; idx=np.where(ends)[0]
    best=idx[np.lexsort((ps[idx],-rec[idx],-f1[idx]))[0]]
    return float(ps[best])

def ece(y,p,bins=15):
    edges=np.linspace(0,1,bins+1); ans=0.0
    for i in range(bins):
        m=(p>=edges[i]) & ((p<=edges[i+1]) if i==bins-1 else (p<edges[i+1]))
        if m.any(): ans+=m.mean()*abs(y[m].mean()-p[m].mean())
    return float(ans)

def metrics(y,p,t,grades=None,patients=None):
    q=(p>=t).astype(int); tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
    d={'threshold':float(t),'n':len(y),'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,
       'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,
       'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),
       'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),'ece15':ece(y,p),
       'tn':tn,'fp':fp,'fn':fn,'tp':tp}
    if grades is not None:
        for g in range(5):
            m=np.asarray(grades)==g; d[f'grade{g}_n']=int(m.sum())
            d[f'grade{g}_positive_rate']=float(q[m].mean()) if m.any() else None
            if g>=2: d[f'grade{g}_recall']=d[f'grade{g}_positive_rate']
    if patients is not None:
        z=pd.DataFrame({'patient_id':patients,'y':y,'p':p}).groupby('patient_id').agg(y=('y','max'),p=('p','max'))
        pq=(z.p.to_numpy()>=t).astype(int); py=z.y.to_numpy().astype(int)
        d['patient_n']=len(z); d['patient_recall']=float(recall_score(py,pq,zero_division=0)); d['patient_fn']=int(((py==1)&(pq==0)).sum())
    return d

def lr_at(ep):
    if ep<WARMUP:return LR*(ep+1)/WARMUP
    q=(ep-WARMUP)/max(1,MAX_EPOCHS-WARMUP-1); return MIN_LR+0.5*(LR-MIN_LR)*(1+math.cos(math.pi*q))

def rng_state(gen): return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'loader':gen.get_state()}
def restore_rng(s,gen):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'].cpu())
    if torch.cuda.is_available(): torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])
    gen.set_state(s['loader'].cpu())

def evaluate(model,loader,device,n,amp_mode):
    model.eval(); probs=np.empty(n,float); ys=np.empty(n,int); vnorm=np.empty((n,VIEWS),float)
    with torch.no_grad():
        for x,y,idx in loader:
            x=x.to(device,non_blocking=True)
            with amp_context(device,amp_mode): z,f=model(x)
            ids=idx.numpy(); probs[ids]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1); ys[ids]=y.numpy().reshape(-1).astype(int); vnorm[ids]=f.norm(dim=-1).cpu().numpy()
    return ys,probs,vnorm

def atomic_checkpoint_save(payload, path: Path):
    tmp=path.with_suffix(path.suffix+'.tmp')
    prev=path.with_name(path.stem+'_prev'+path.suffix)
    torch.save(payload,tmp)
    if path.exists():
        if prev.exists(): prev.unlink()
        path.replace(prev)
    tmp.replace(path)

def amp_context(device, mode):
    if mode=='off':
        return torch.autocast(device_type='cuda', enabled=False)
    dtype=torch.bfloat16 if mode=='bf16' else torch.float16
    return torch.autocast(device_type='cuda',dtype=dtype)

def main(args):
    smoke=args.smoke_test; batch=args.batch_size; workers=args.workers; accum=args.accum_steps; mode=args.forward_mode; amp_mode=args.amp; task=args.task; run_seed=args.seed
    if task!='direct': raise ValueError('This runner trains the Direct endpoint only')
    protocol=f'{PROTOCOL_BASE}_S{run_seed}_V1'
    cache_dir=Path(args.cache_dir).expanduser().resolve()
    if os.name == 'nt' and cache_dir.drive.upper() != 'D:': raise RuntimeError(f'CACHE_ROOT must be on D drive, got: {cache_dir}')
    if not cache_dir.is_dir(): raise FileNotFoundError(f'Cache directory not found: {cache_dir}')
    tag=f'b{batch}w{workers}a{accum}_{mode}'
    OUT=ROOT / (f'{OUT_BASE}_s{run_seed}_v1_' + tag + ('_bench' if args.benchmark_steps else '') + ('_smoke' if smoke else ''))
    OUT.mkdir(exist_ok=True); set_seed(run_seed); device='cuda'; assert torch.cuda.is_available()
    m=pd.read_csv(MANIFEST); required=['image','image_path','original_image_path','patient_id','eye','dr_grade','stage1_target_geq1','stage2_eligible','stage2_target_geq2','direct_target_geq2','split']
    missing=[c for c in required if c not in m.columns]
    if missing: raise KeyError(f'missing manifest columns: {missing}')
    tr=m[m.split.astype(str).str.lower().isin(['train','training'])].copy(); va=m[m.split.astype(str).str.lower().isin(['val','valid','validation'])].copy()
    if task=='stage2':
        tr=tr[tr.stage2_eligible.astype(float)==1].copy(); va=va[va.stage2_eligible.astype(float)==1].copy()
    target_col=TARGET_BY_TASK[task]
    if tr[target_col].isna().any() or va[target_col].isna().any(): raise RuntimeError(f'NaN in {target_col}')
    if smoke: tr=tr.head(8).copy(); va=va.head(8).copy()
    expected_cache={f"{str(x)}.png" for x in pd.concat([tr['image'],va['image']]).astype(str)}
    missing_cache=[name for name in expected_cache if not (cache_dir/name).is_file()]
    if missing_cache: raise RuntimeError(f'Missing required D-drive cache files: {len(missing_cache)}; examples={missing_cache[:10]}')
    if args.benchmark_steps: tr=tr.head(max(batch*args.benchmark_steps, batch)).copy(); va=va.head(max(batch*min(args.benchmark_steps,50),batch)).copy()
    # Protected splits are not materialized.
    if not set(m.split.astype(str).str.lower().unique()).issuperset({'train','val'}): raise RuntimeError('train/val split missing')
    audit={'manifest':str(MANIFEST),'manifest_sha256':sha256(MANIFEST),'train_n':len(tr),'val_n':len(va),'protected_internal_access':False,'protected_external_access':False,
           'view_order':['global_preprocessed','top_left_65','top_right_65','bottom_left_65','bottom_right_65']}
    (OUT/'INPUT_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    g=torch.Generator().manual_seed(run_seed)
    worker_init=partial(seed_worker, run_seed=run_seed)
    tl=DataLoader(MultiViewDataset(tr,True,task,cache_dir),batch_size=batch,shuffle=True,num_workers=workers,pin_memory=True,persistent_workers=workers>0,prefetch_factor=args.prefetch if workers>0 else None,worker_init_fn=worker_init,generator=g)
    vl=DataLoader(MultiViewDataset(va,False,task,cache_dir),batch_size=batch,shuffle=False,num_workers=workers,pin_memory=True,persistent_workers=workers>0,prefetch_factor=args.prefetch if workers>0 else None,worker_init_fn=worker_init)
    model=SwinMVEqualMean(mode).to(device); opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD); crit=nn.BCEWithLogitsLoss(); scaler=torch.amp.GradScaler('cuda',enabled=(amp_mode=='fp16'))
    config={'protocol':protocol,'task':task,'target_col':target_col,'model':MODEL_NAME,'seed':run_seed,'batch':batch,'accum_steps':accum,'effective_batch':batch*accum,'workers':workers,'prefetch':args.prefetch,'forward_mode':mode,
            'input':INPUT,'views':VIEWS,'crop_fraction':CROP_FRACTION,'fusion':'equal_feature_mean','view_source':'global=image_path; local=CLAHE cache if present else original_image_path + CLAHE','cache_dir':str(cache_dir) if cache_dir else None,
            'augmentation':'shared HFlip+VFlip+Rotation10+BrightnessContrast0.10 after fixed pseudo-view creation','precision':amp_mode,'grad_scaler_enabled':bool(amp_mode=='fp16'),'optimizer':'AdamW','lr':LR,
            'min_lr':MIN_LR,'weight_decay':WD,'warmup':WARMUP,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'drop_path':DROP_PATH,'loss':'raw BCE',
            'threshold_policy':'exact unique F1 then recall then lower threshold','manifest_sha256':sha256(MANIFEST),'internal_access':False,'external_access':False,'smoke':smoke}
    start=0; best=None; bad=0; hist=[]; last=OUT/'last.pth'
    if last.exists() and not smoke:
        ck=torch.load(last,map_location='cpu',weights_only=False)
        if ck['config']!=config: raise RuntimeError('Resume config mismatch')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); scaler.load_state_dict(ck.get('scaler',scaler.state_dict())); start=ck['epoch']+1; best=ck['best']; bad=ck['bad']; hist=ck['history']; restore_rng(ck['rng'],g); print('[RESUME]',start)
    epochs=1 if (smoke or args.benchmark_steps) else MAX_EPOCHS
    for ep in range(start,epochs):
        lr=lr_at(ep)
        for pg in opt.param_groups: pg['lr']=lr
        model.train(); losses=[]; t0=time.time(); opt.zero_grad(set_to_none=True); torch.cuda.reset_peak_memory_stats()
        for step,(x,y,_) in enumerate(tl,1):
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
            with amp_context(device,amp_mode): z,_=model(x); loss=crit(z.float(),y)/accum
            if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
            scaler.scale(loss).backward(); losses.append(float(loss.detach())*accum)
            if step%accum==0 or step==len(tl): scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if args.benchmark_steps and step>=args.benchmark_steps: break
        y,p,vn=evaluate(model,vl,device,len(va),amp_mode); th=exact_threshold(y,p); met=metrics(y,p,th,va.dr_grade.to_numpy(),va.patient_id.astype(str).to_numpy())
        row={'epoch':ep,'train_loss':float(np.mean(losses)),'seconds':time.time()-t0,'lr':lr,'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mb':torch.cuda.max_memory_reserved()/2**20,**{'val_'+k:v for k,v in met.items()}}
        hist.append(row); print(json.dumps(row)); (OUT/'history.json').write_text(json.dumps(hist,indent=2),encoding='utf-8')
        improved=best is None or met['f1']>best['f1']+1e-12 or (abs(met['f1']-best['f1'])<=1e-12 and (met['recall']>best['recall']+1e-12 or (abs(met['recall']-best['recall'])<=1e-12 and th<best['threshold'])))
        if improved:
            best={**met,'epoch':ep}; bad=0; atomic_checkpoint_save({'model':model.state_dict(),'best':best,'config':config,'manifest_sha256':config['manifest_sha256'],'protocol':protocol},OUT/'best_f1.pth')
            out=va[['image','patient_id','eye','dr_grade','image_path','original_image_path','stage1_target_geq1','stage2_eligible','stage2_target_geq2','direct_target_geq2']].copy(); out['y_true']=y; out['probability']=p; out['prediction']=(p>=th).astype(int)
            for j,name in enumerate(['global','top_left','top_right','bottom_left','bottom_right']): out[f'feature_norm_{name}']=vn[:,j]
            out.to_csv(OUT/'best_f1_validation_predictions.csv',index=False,float_format='%.17g'); (OUT/'best_f1_metrics.json').write_text(json.dumps(best,indent=2),encoding='utf-8')
        else: bad+=1
        if not smoke: atomic_checkpoint_save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'epoch':ep,'best':best,'bad':bad,'history':hist,'rng':rng_state(g),'config':config,'manifest_sha256':config['manifest_sha256'],'protocol':protocol},last)
        if bad>=PATIENCE: print('[EARLY STOP]'); break
    result={'decision':'BENCHMARK_PASS' if args.benchmark_steps else ('SMOKE_PASS' if smoke else 'PASS'),'best':best,'config':config}; (OUT/('SMOKE_COMPLETE.json' if smoke else 'RUN_COMPLETE.json')).write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))

if __name__=='__main__':
    import multiprocessing as mp; mp.freeze_support(); ap=argparse.ArgumentParser()
    ap.add_argument('--smoke-test',action='store_true'); ap.add_argument('--benchmark-steps',type=int,default=0)
    ap.add_argument('--batch-size',type=int,default=4); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--accum-steps',type=int,default=4)
    ap.add_argument('--forward-mode',choices=['batched','sequential'],default='batched'); ap.add_argument('--prefetch',type=int,default=2)
    ap.add_argument('--cache-dir',default=r'D:\EyePACS_CACHE\mv_native_clahe_cache_v1'); ap.add_argument('--amp',choices=['bf16','fp16','off'],default='bf16'); ap.add_argument('--seed',type=int,choices=[1234,2025],required=True); ap.add_argument('--task',choices=['direct'],default='direct')
    args=ap.parse_args(); main(args)
