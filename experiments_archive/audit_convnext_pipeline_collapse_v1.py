from __future__ import annotations
import json, math, random, sys, traceback, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from eyepacs2stage.manifest import ManifestTable
from eyepacs2stage.dataset import EyePACSTaskDataset
from eyepacs2stage.transforms import build_transforms
from eyepacs2stage.models import build_model
from eyepacs2stage.reproducibility import set_global_seed

MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT=ROOT/'convnext_pipeline_collapse_audit_v1'

def collect_balanced(ds, per_class=24, max_scan=3000):
    idx={0:[],1:[]}
    for i in range(min(len(ds),max_scan)):
        item=ds[i]; y=int(float(item['target']))
        if y in idx and len(idx[y])<per_class: idx[y].append(i)
        if all(len(v)>=per_class for v in idx.values()): break
    if any(len(v)<per_class for v in idx.values()):
        raise RuntimeError(f'Could not form balanced subset: { {k:len(v) for k,v in idx.items()} }')
    return idx[0]+idx[1]

def batch_stats(batch):
    x=batch['image_tensor'].float();y=batch['target'].float().view(-1)
    return {'shape':list(x.shape),'min':float(x.min()),'max':float(x.max()),'mean':float(x.mean()),'std':float(x.std()),'finite':bool(torch.isfinite(x).all()),'positive':int(y.sum()),'negative':int(len(y)-y.sum())}

def classifier_info(model):
    names=[]
    for n,p in model.named_parameters():
        if p.requires_grad and (n.endswith('weight') or n.endswith('bias')): names.append({'name':n,'shape':list(p.shape),'mean':float(p.detach().float().mean()),'std':float(p.detach().float().std()) if p.numel()>1 else 0.0})
    return names[-8:]

def infer(model,loader,device,dtype):
    model.eval();ys=[];ps=[];logits=[]
    with torch.no_grad():
        for b in loader:
            x=b['image_tensor'].to(device);y=b['target'].view(-1).numpy()
            with torch.autocast('cuda',dtype=dtype): z=model(x).view(-1)
            p=torch.sigmoid(z).float().cpu().numpy();ys.extend(y.tolist());ps.extend(p.tolist());logits.extend(z.float().cpu().tolist())
    y=np.asarray(ys);p=np.asarray(ps);z=np.asarray(logits)
    return {'n':len(y),'auc':float(roc_auc_score(y,p)),'prob_mean':float(p.mean()),'prob_std':float(p.std()),'prob_min':float(p.min()),'prob_max':float(p.max()),'logit_mean':float(z.mean()),'logit_std':float(z.std()),'positive_prob_mean':float(p[y==1].mean()),'negative_prob_mean':float(p[y==0].mean()),'class_gap':float(p[y==1].mean()-p[y==0].mean())}

def locate_head(model):
    for name in ['head','classifier','fc']:
        obj=getattr(model,name,None)
        if isinstance(obj,nn.Module): return name,obj
    raise RuntimeError('Classifier head not found')

def head_probe(model,train_loader,val_loader,device,dtype,steps=30):
    head_name,head=locate_head(model)
    for p in model.parameters(): p.requires_grad=False
    for p in head.parameters(): p.requires_grad=True
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=0.0);crit=nn.BCEWithLogitsLoss();rec=[];it=iter(train_loader)
    model.train()
    for s in range(steps):
        try:b=next(it)
        except StopIteration:it=iter(train_loader);b=next(it)
        x=b['image_tensor'].to(device);y=b['target'].float().view(-1).to(device);opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=dtype):z=model(x).view(-1);loss=crit(z,y)
        if not torch.isfinite(loss):raise FloatingPointError(f'head probe nonfinite at {s}')
        loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(head.parameters(),5.0));opt.step()
        rec.append({'step':s,'loss':float(loss),'grad_norm':gn,'logit_std':float(z.detach().float().std())})
    return {'head_name':head_name,'records':rec,'validation_after':infer(model,val_loader,device,dtype)}

def main():
    OUT.mkdir(exist_ok=True);set_global_seed(42);device=torch.device('cuda');train_t,val_t=build_transforms(384)
    trtab=ManifestTable(str(MANIFEST),'direct','train');vatab=ManifestTable(str(MANIFEST),'direct','val')
    tr=EyePACSTaskDataset(trtab,train_t,verify_paths=False);va=EyePACSTaskDataset(vatab,val_t,verify_paths=False)
    tri=collect_balanced(tr,24);vai=collect_balanced(va,24)
    g=torch.Generator().manual_seed(42)
    trl=DataLoader(Subset(tr,tri),batch_size=4,shuffle=True,num_workers=0,generator=g);val=DataLoader(Subset(va,vai),batch_size=4,shuffle=False,num_workers=0)
    first=next(iter(val));res={'audit':'CONVNEXT_PIPELINE_COLLAPSE_V1','manifest':str(MANIFEST),'subset':{'train_indices':tri,'val_indices':vai},'input_stats':batch_stats(first),'models':{},'decision':'REVIEW'}
    for name,dtype in [('convnextv2_base',torch.bfloat16),('densenet121',torch.float16)]:
        set_global_seed(42);m=build_model(name,pretrained=True).to(device)
        initial=infer(m,val,device,dtype);info=classifier_info(m);probe=head_probe(m,trl,val,device,dtype,30)
        res['models'][name]={'dtype':str(dtype),'classifier_info':info,'initial_validation':initial,'head_only_probe':probe}
        del m;torch.cuda.empty_cache()
    c=res['models']['convnextv2_base'];d=res['models']['densenet121']
    if abs(c['initial_validation']['class_gap'])<1e-4 and c['head_only_probe']['validation_after']['auc']<0.55 and d['head_only_probe']['validation_after']['auc']>=0.55:
        res['decision']='CONVNEXT_PRETRAINING_OR_PREPROCESSING_SPECIFIC'
    elif d['head_only_probe']['validation_after']['auc']<0.55:
        res['decision']='SHARED_PIPELINE_OR_LABEL_PROBLEM'
    else:res['decision']='CONVNEXT_FULL_FINETUNE_SPECIFIC'
    (OUT/'CONVNEXT_PIPELINE_COLLAPSE_AUDIT.json').write_text(json.dumps(res,indent=2),encoding='utf-8');print(json.dumps({'decision':res['decision'],'input_stats':res['input_stats'],'summary':{k:{'initial':v['initial_validation'],'after':v['head_only_probe']['validation_after']} for k,v in res['models'].items()}},indent=2))
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.mkdir(exist_ok=True);p={'audit':'CONVNEXT_PIPELINE_COLLAPSE_V1','decision':'FAIL','error':repr(e),'traceback':traceback.format_exc()};(OUT/'CONVNEXT_PIPELINE_COLLAPSE_AUDIT.json').write_text(json.dumps(p,indent=2),encoding='utf-8');raise
