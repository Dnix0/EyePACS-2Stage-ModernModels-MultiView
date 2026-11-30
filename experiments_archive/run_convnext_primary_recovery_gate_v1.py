from __future__ import annotations
import csv, hashlib, json, random, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from eyepacs2stage.manifest import ManifestTable
from eyepacs2stage.dataset import EyePACSTaskDataset
from eyepacs2stage.transforms import build_transforms
from eyepacs2stage.models import build_model
from eyepacs2stage.reproducibility import set_global_seed, seed_worker
from eyepacs2stage.sampling import EpochRandomSampler

MANIFEST = ROOT / 'data' / 'manifests' / 'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT = ROOT / 'outputs_convnext_primary_recovery_gate_v1'
SEED = 42
BATCH = 4
WORKERS = 4
HEAD_LR = 5e-5
BACKBONE_LR = 5e-6
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0


def sha256(path: Path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def get_head(model):
    head=getattr(model,'head',None)
    if head is None: raise RuntimeError('ConvNeXt head not found')
    return head

def is_no_decay(name, p, head_prefix='head.'):
    low=name.lower()
    return p.ndim == 1 or name.endswith('.bias') or 'norm' in low or 'grn' in low or 'gamma' in low or 'beta' in low

def make_optimizer(model, phase):
    groups={'backbone_decay':[], 'backbone_no_decay':[], 'head_decay':[], 'head_no_decay':[]}
    for name,p in model.named_parameters():
        if not p.requires_grad: continue
        is_head=name.startswith('head.')
        key=('head_' if is_head else 'backbone_') + ('no_decay' if is_no_decay(name,p) else 'decay')
        groups[key].append(p)
    param_groups=[]; summary={}
    for key,pars in groups.items():
        if not pars: continue
        lr=HEAD_LR if key.startswith('head_') else BACKBONE_LR
        wd=0.0 if key.endswith('no_decay') else WEIGHT_DECAY
        param_groups.append({'params':pars,'lr':lr,'weight_decay':wd,'group_name':key})
        summary[key]={'tensor_count':len(pars),'parameter_count':sum(p.numel() for p in pars),'lr':lr,'weight_decay':wd}
    return torch.optim.AdamW(param_groups), summary

def threshold_f1(y,p):
    best=(0.5,-1.0)
    for t in np.linspace(0.01,0.99,99):
        f=f1_score(y,(p>=t).astype(np.int64),zero_division=0)
        if f>best[1]:best=(float(t),float(f))
    return best

def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]; total=0.0; n=0; criterion=nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for batch in loader:
            x=batch['image_tensor'].to(device,non_blocking=True); y=batch['target'].float().view(-1).to(device)
            with torch.autocast('cuda',dtype=torch.bfloat16): logits=model(x).view(-1); loss=criterion(logits,y)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss): raise FloatingPointError('Non-finite validation output')
            prob=torch.sigmoid(logits).float().cpu().numpy(); ys.extend(y.cpu().numpy().tolist()); ps.extend(prob.tolist()); total += float(loss)*len(y); n += len(y)
    y=np.asarray(ys,dtype=np.int64); p=np.asarray(ps,dtype=np.float64); t,f=threshold_f1(y,p)
    return {'n':int(n),'loss':total/n,'auroc':float(roc_auc_score(y,p)),'f1':f,'threshold':t,'prob_mean':float(p.mean()),'prob_std':float(p.std()),'prob_min':float(p.min()),'prob_max':float(p.max()),'positive_prob_mean':float(p[y==1].mean()),'negative_prob_mean':float(p[y==0].mean()),'class_gap':float(p[y==1].mean()-p[y==0].mean())}, y, p

def train_epoch(model, loader, optimizer, device, phase, epoch_seed):
    model.train(); criterion=nn.BCEWithLogitsLoss(); total=0.0; n=0; skipped=0; grad_norms=[]
    if hasattr(loader.sampler,'set_epoch'):loader.sampler.set_epoch(epoch_seed)
    for step,batch in enumerate(loader):
        x=batch['image_tensor'].to(device,non_blocking=True); y=batch['target'].float().view(-1).to(device); optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16): logits=model(x).view(-1); loss=criterion(logits,y)
        if not torch.isfinite(logits).all() or not torch.isfinite(loss): raise FloatingPointError(f'{phase}: non-finite logits/loss at step {step}')
        loss.backward(); gn=torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP)
        if not torch.isfinite(gn): skipped += 1; optimizer.zero_grad(set_to_none=True); continue
        optimizer.step(); total += float(loss)*len(y); n += len(y); grad_norms.append(float(gn))
    if n==0: raise FloatingPointError(f'{phase}: no finite optimizer updates')
    return {'loss':total/n,'samples':n,'skipped_steps':skipped,'grad_norm_mean':float(np.mean(grad_norms)),'grad_norm_max':float(np.max(grad_norms))}

def save_checkpoint(path, model, optimizer, phase, train_metrics, val_metrics, group_summary):
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'phase':phase,'train_metrics':train_metrics,'val_metrics':val_metrics,'optimizer_groups':group_summary,'seed':SEED},path)

def main():
    set_global_seed(SEED); OUT.mkdir(exist_ok=True); device=torch.device('cuda')
    train_t,val_t=build_transforms(384)
    tr=EyePACSTaskDataset(ManifestTable(str(MANIFEST),'direct','train'),train_t,verify_paths=False)
    va=EyePACSTaskDataset(ManifestTable(str(MANIFEST),'direct','val'),val_t,verify_paths=False)
    tg=torch.Generator().manual_seed(SEED); vg=torch.Generator().manual_seed(SEED+100000)
    common=dict(batch_size=BATCH,num_workers=WORKERS,pin_memory=True,worker_init_fn=seed_worker,persistent_workers=False)
    tl=DataLoader(tr,sampler=EpochRandomSampler(tr,SEED),generator=tg,**common)
    vl=DataLoader(va,shuffle=False,generator=vg,**common)
    model=build_model('convnextv2_base',pretrained=True).to(device)
    initial,_,_=evaluate(model,vl,device)
    result={'audit':'CONVNEXT_PRIMARY_RECOVERY_GATE_V1','config':{'seed':SEED,'batch_size':BATCH,'workers':WORKERS,'head_warmup_epochs':1,'full_finetune_diagnostic_epochs':1,'head_lr':HEAD_LR,'backbone_lr':BACKBONE_LR,'weight_decay':WEIGHT_DECAY,'no_decay':'LayerNorm, GRN, bias, 1D parameters','precision':'bfloat16','loss':'BCEWithLogitsLoss','grad_clip':GRAD_CLIP,'manifest':str(MANIFEST),'manifest_sha256':sha256(MANIFEST)},'initial_validation':initial,'phases':{},'decision':'RUNNING'}
    # Phase 1: head-only warm-up
    for p in model.parameters():p.requires_grad=False
    for p in get_head(model).parameters():p.requires_grad=True
    opt1,groups1=make_optimizer(model,'head_warmup'); t0=time.time(); tr1=train_epoch(model,tl,opt1,device,'head_warmup',0); va1,_,_=evaluate(model,vl,device); sec1=time.time()-t0
    result['phases']['head_warmup']={'train':tr1,'validation':va1,'optimizer_groups':groups1,'seconds':sec1};save_checkpoint(OUT/'head_warmup_epoch0.pth',model,opt1,'head_warmup',tr1,va1,groups1)
    # Phase 2: differential full fine-tuning diagnostic
    for p in model.parameters():p.requires_grad=True
    opt2,groups2=make_optimizer(model,'full_finetune');t0=time.time();tr2=train_epoch(model,tl,opt2,device,'full_finetune',1);va2,y,p=evaluate(model,vl,device);sec2=time.time()-t0
    result['phases']['full_finetune']={'train':tr2,'validation':va2,'optimizer_groups':groups2,'seconds':sec2};save_checkpoint(OUT/'full_finetune_epoch1.pth',model,opt2,'full_finetune',tr2,va2,groups2)
    gates={'finite':all(np.isfinite([tr1['loss'],va1['loss'],tr2['loss'],va2['loss'],va2['auroc'],va2['prob_std'],va2['class_gap']])),'auroc_gt_0_60':va2['auroc']>0.60,'prob_std_gt_0':va2['prob_std']>0.0,'class_gap_gt_0':va2['class_gap']>0.0,'no_skipped_steps':tr1['skipped_steps']==0 and tr2['skipped_steps']==0}
    result['gates']=gates;result['decision']='PASS' if all(gates.values()) else 'FAIL_PRETRAINED_TRANSFORM_AUDIT_NEXT'
    np.savez_compressed(OUT/'full_finetune_validation_predictions.npz',y_true=y,y_prob=p)
    (OUT/'CONVNEXT_PRIMARY_RECOVERY_GATE.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'decision':result['decision'],'initial_validation':initial,'head_warmup_validation':va1,'full_finetune_validation':va2,'gates':gates,'seconds':{'head_warmup':sec1,'full_finetune':sec2}},indent=2))

if __name__=='__main__':
    try:main()
    except Exception as e:
        OUT.mkdir(exist_ok=True); payload={'audit':'CONVNEXT_PRIMARY_RECOVERY_GATE_V1','decision':'FAIL_EXCEPTION','error':repr(e),'traceback':traceback.format_exc()};(OUT/'CONVNEXT_PRIMARY_RECOVERY_GATE.json').write_text(json.dumps(payload,indent=2),encoding='utf-8');raise
