import gc, hashlib, json, math, os, random, sys, time, traceback, types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ROOT=Path(__file__).resolve().parent
REPO=ROOT/'third_party'/'RETFound_official'
PRETRAINED=ROOT/'pretrained_weights'/'RETFound_mae_natureCFP'/'RETFound_mae_natureCFP.pth'
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT=ROOT/'outputs_retfound_mae_naturecfp_direct_s42_b16w2_v2_retinal_conservative'
OUT.mkdir(exist_ok=True)

PROTOCOL='RETFOUND_MAE_NATURECFP_DIRECT_S42_B16W2_V2_RETINAL_CONSERVATIVE'
SEED=42; BATCH=16; WORKERS=2; INPUT=224
MAX_EPOCHS=50; PATIENCE=10; WARMUP_EPOCHS=10
BASE_LR=5e-3; ACTUAL_LR=BASE_LR*BATCH/256
MIN_LR=1e-6; WEIGHT_DECAY=0.05; LAYER_DECAY=0.65; DROP_PATH=0.2
LABEL_SMOOTHING=0.1; CLIP_GRAD=None
REPO_COMMIT='ae9a9ecf37857cf47b8aa9f87cd6f710d75db287'
PRETRAINED_SHA='e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485'


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''): h.update(b)
    return h.hexdigest()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False


def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch_cpu':torch.get_rng_state(),'torch_cuda':torch.cuda.get_rng_state_all()}


def restore_rng(r):
    random.setstate(r['python']); np.random.set_state(r['numpy']); torch.set_rng_state(r['torch_cpu']); torch.cuda.set_rng_state_all(r['torch_cuda'])


def resolve_path(row):
    for c in ['image_path','cached_path','path','filepath','file_path']:
        if c in row.index and str(row[c]).strip() and str(row[c]).lower()!='nan':
            p=Path(str(row[c])); return p if p.is_absolute() else ROOT/p
    raise KeyError('No image path column')


def target_col(df):
    for c in ['direct_target_geq2','y_ge2','label_geq2','stage2_target_geq2']:
        if c in df.columns: return c
    if 'dr_grade' in df.columns: return None
    raise KeyError('No Grade>=2 target column')


class ManifestDataset(Dataset):
    def __init__(self,frame,train):
        self.frame=frame.reset_index(drop=True); self.train=train
        if train:
            self.transform=transforms.Compose([
                transforms.RandomResizedCrop(INPUT,scale=(0.95,1.0),ratio=(0.95,1.05),interpolation=InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05, hue=0.0),
                transforms.ToTensor(),
                transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
            ])
        else:
            self.transform=transforms.Compose([
                transforms.Resize(256,interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(INPUT),
                transforms.ToTensor(),
                transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
            ])
        self.tcol=target_col(self.frame)
    def __len__(self): return len(self.frame)
    def __getitem__(self,i):
        r=self.frame.iloc[i]; p=resolve_path(r)
        with Image.open(p) as im: x=self.transform(im.convert('RGB'))
        y=int(r[self.tcol]) if self.tcol else int(float(r['dr_grade'])>=2)
        meta={k:r[k] if k in r.index else '' for k in ['manifest_row','patient_id','eye','dr_grade','image_name','image_path']}
        return x,torch.tensor([y],dtype=torch.float32),meta


def worker_init_fn(worker_id):
    s=SEED+worker_id; random.seed(s); np.random.seed(s); torch.manual_seed(s)


def compat_model():
    sys.path.insert(0,str(REPO))
    import models_vit
    from util.pos_embed import interpolate_pos_embed
    from timm.layers import trunc_normal_
    model=models_vit.__dict__['RETFound_mae'](img_size=INPUT,num_classes=1,drop_path_rate=DROP_PATH,global_pool=True)
    ck=torch.load(PRETRAINED,map_location='cpu',weights_only=False)
    state=dict(ck['model'])
    for k in list(state):
        if k=='mask_token' or k.startswith('decoder_'): del state[k]
    interpolate_pos_embed(model,state)
    msg=model.load_state_dict(state,strict=False)
    trunc_normal_(model.head.weight,std=2e-5)
    if model.head.bias is not None: nn.init.zeros_(model.head.bias)
    def forward(self,x):
        feat=self.forward_features(x)
        if feat.ndim==3: feat=feat[:,0,:] if feat.shape[1]==1 else feat.mean(dim=1)
        out=self.head(feat)
        return out.unsqueeze(-1) if out.ndim==1 else out
    model.forward=types.MethodType(forward,model)
    return model,list(msg.missing_keys),list(msg.unexpected_keys)


def exact_threshold(y,p):
    best=None; tol=1e-12
    for t in np.unique(p):
        pred=p>=t; tp=np.sum((pred==1)&(y==1)); fp=np.sum((pred==1)&(y==0)); fn=np.sum((pred==0)&(y==1))
        precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.; f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        cand=(f1,recall,-float(t),float(t))
        if best is None or f1>best[0]+tol or (abs(f1-best[0])<=tol and (recall>best[1]+tol or (abs(recall-best[1])<=tol and t<best[3]))): best=cand
    return best[3]


def metrics(y,p,t):
    pred=(p>=t).astype(int); y=y.astype(int)
    tp=int(np.sum((pred==1)&(y==1))); tn=int(np.sum((pred==0)&(y==0))); fp=int(np.sum((pred==1)&(y==0))); fn=int(np.sum((pred==0)&(y==1)))
    precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.; specificity=tn/(tn+fp) if tn+fp else 0.; f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    eps=1e-7; pc=np.clip(p,eps,1-eps)
    return {'threshold':float(t),'n':len(y),'accuracy':float((tp+tn)/len(y)),'precision':precision,'recall':recall,'specificity':specificity,'f1':f1,'auroc':float(roc_auc_score(y,p)),'brier':float(np.mean((p-y)**2)),'nll':float(-np.mean(y*np.log(pc)+(1-y)*np.log(1-pc))),'tn':tn,'fp':fp,'fn':fn,'tp':tp}


def evaluate(model,loader,device):
    model.eval(); ys=[]; ps=[]; rows=[]
    with torch.no_grad():
        for x,y,meta in loader:
            x=x.to(device,non_blocking=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): logits=model(x)
            prob=torch.sigmoid(logits.float()).cpu().numpy().reshape(-1)
            ys.extend(y.numpy().reshape(-1).astype(int).tolist()); ps.extend(prob.tolist())
            n=len(prob)
            for j in range(n): rows.append({k:(meta[k][j].item() if torch.is_tensor(meta[k][j]) else meta[k][j]) for k in meta})
    y=np.asarray(ys); p=np.asarray(ps); t=exact_threshold(y,p); m=metrics(y,p,t)
    for i,r in enumerate(rows): r.update(y_true=int(y[i]),probability=float(p[i]),prediction=int(p[i]>=t))
    return m,rows


def lr_factor(epoch_progress):
    if epoch_progress<WARMUP_EPOCHS: return max(epoch_progress/WARMUP_EPOCHS,1e-6)
    q=(epoch_progress-WARMUP_EPOCHS)/max(1,MAX_EPOCHS-WARMUP_EPOCHS)
    min_factor=MIN_LR/ACTUAL_LR
    return min_factor+(1-min_factor)*0.5*(1+math.cos(math.pi*q))


def atomic_save(obj,path):
    tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(obj,tmp); os.replace(tmp,path)


def main():
    if sha256(PRETRAINED)!=PRETRAINED_SHA: raise RuntimeError('Pretrained SHA256 mismatch')
    set_seed(SEED); device=torch.device('cuda')
    data=pd.read_csv(MANIFEST); split_col='split' if 'split' in data.columns else 'set'
    train=data[data[split_col].astype(str).str.lower().isin(['train','training'])].copy(); val=data[data[split_col].astype(str).str.lower().isin(['val','validation'])].copy()
    if len(train)==0 or len(val)==0: raise RuntimeError('Missing train or validation rows')
    generator=torch.Generator().manual_seed(SEED)
    train_loader=DataLoader(ManifestDataset(train,True),batch_size=BATCH,shuffle=True,num_workers=WORKERS,pin_memory=True,drop_last=True,persistent_workers=True,prefetch_factor=2,worker_init_fn=worker_init_fn,generator=generator)
    val_loader=DataLoader(ManifestDataset(val,False),batch_size=BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,drop_last=False,persistent_workers=True,prefetch_factor=2,worker_init_fn=worker_init_fn)
    model,missing,unexpected=compat_model(); model.to(device)
    sys.path.insert(0,str(REPO)); import util.lr_decay as lrd
    groups=lrd.param_groups_lrd(model,weight_decay=WEIGHT_DECAY,no_weight_decay_list=model.no_weight_decay() if hasattr(model,'no_weight_decay') else [],layer_decay=LAYER_DECAY)
    optimizer=torch.optim.AdamW(groups,lr=ACTUAL_LR)
    criterion=nn.BCEWithLogitsLoss(); history=[]; best=None; early=0; start=0
    config={'protocol':PROTOCOL,'model':'RETFound_mae','checkpoint':'RETFound_mae_natureCFP','checkpoint_sha256':PRETRAINED_SHA,'official_commit':REPO_COMMIT,'seed':SEED,'batch_size':BATCH,'workers':WORKERS,'input_size':INPUT,'precision':'bfloat16','grad_scaler':'not_applicable_bf16','optimizer':'AdamW','base_lr':BASE_LR,'actual_lr':ACTUAL_LR,'min_lr':MIN_LR,'weight_decay':WEIGHT_DECAY,'layer_decay':LAYER_DECAY,'warmup_epochs':WARMUP_EPOCHS,'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'drop_path':DROP_PATH,'loss':'BCEWithLogitsLoss with label smoothing targets','label_smoothing':LABEL_SMOOTHING,'augmentation':'MildRandomResizedCrop224(scale=0.95-1.0,ratio=0.95-1.05) + HFlip + MildColorJitter; no RandAugment; no RandomErasing','threshold_policy':'exact_unique_F1_then_recall_then_lower_threshold','primary_split':'validation','protected_internal_access':False,'protected_external_access':False,'manifest_sha256':sha256(MANIFEST),'missing_keys':missing,'unexpected_keys':unexpected,'compatibility_forward':True}
    last=OUT/'last.pth'
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False); model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer']); start=ck['epoch']+1; history=ck['history']; best=ck['best']; early=ck['early_counter']; generator.set_state(ck['loader_generator']); restore_rng(ck['rng']); print('[RESUME] epoch',start)
    total_steps=len(train_loader)
    for epoch in range(start,MAX_EPOCHS):
        model.train(); losses=[]; t0=time.time()
        for step,(x,y,_) in enumerate(train_loader):
            progress=epoch+step/total_steps; factor=lr_factor(progress)
            for g in optimizer.param_groups: g['lr']=ACTUAL_LR*factor*g.get('lr_scale',1.0)
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); target=y*(1-LABEL_SMOOTHING)+0.5*LABEL_SMOOTHING
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): logits=model(x); loss=criterion(logits,target)
            if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
            loss.backward()
            if CLIP_GRAD: torch.nn.utils.clip_grad_norm_(model.parameters(),CLIP_GRAD)
            optimizer.step(); losses.append(float(loss.item()))
        val_metrics,rows=evaluate(model,val_loader,device)
        rec={'epoch':epoch,'train_loss':float(np.mean(losses)),'seconds':time.time()-t0,'lr':optimizer.param_groups[-1]['lr'],**{f'val_{k}':v for k,v in val_metrics.items()}}
        history.append(rec); print(json.dumps(rec))
        improved=best is None or val_metrics['f1']>best['f1']+1e-12
        if improved:
            best={**val_metrics,'epoch':epoch}; early=0
            light={'model':model.state_dict(),'best':best,'config':config,'epoch':epoch}
            atomic_save(light,OUT/'best_f1.pth')
            pd.DataFrame(rows).to_csv(OUT/'best_f1_validation_predictions.csv',index=False)
            (OUT/'best_f1_metrics.json').write_text(json.dumps(best,indent=2),encoding='utf-8')
        else: early+=1
        full={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'history':history,'best':best,'early_counter':early,'rng':rng_state(),'loader_generator':generator.get_state(),'config':config}
        atomic_save(full,last)
        (OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        if early>=PATIENCE: break
    result={'decision':'PASS','last_epoch':history[-1]['epoch'],'best':best,'config':config}
    (OUT/'RUN_COMPLETE.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))

if __name__=='__main__': main()
