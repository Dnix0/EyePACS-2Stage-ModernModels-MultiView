from __future__ import annotations
import argparse, hashlib, json, math, random, sys, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
TYPE_NAMES=['convnextv2_base','deit3_base_384','maxvit_tiny_384']

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def tensor_digest(model):
    h=hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()

def selected_params(model):
    ps=[p for p in model.parameters() if p.requires_grad]
    picks=[]
    for i in sorted(set([0,len(ps)//2,len(ps)-1])):
        picks.append(ps[i].detach().float().cpu().clone())
    return picks

def max_delta(before,model):
    ps=[p for p in model.parameters() if p.requires_grad]
    after=[ps[i].detach().float().cpu() for i in sorted(set([0,len(ps)//2,len(ps)-1]))]
    return max(float((a-b).abs().max()) for a,b in zip(after,before))

def run_once(build_model,name,seed,steps=4):
    seed_all(seed)
    device=torch.device('cuda')
    model=build_model(name,pretrained=True).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=True)
    g=torch.Generator(device='cpu');g.manual_seed(seed+7000)
    xs=[torch.randn(4,3,384,384,generator=g) for _ in range(steps)]
    ys=[torch.tensor([[0.],[1.],[0.],[1.]]) for _ in range(steps)]
    records=[]; successful=0; skipped=0
    for idx,(x,y) in enumerate(zip(xs,ys)):
        x=x.to(device);y=y.to(device);before=selected_params(model);old_scale=float(scaler.get_scale())
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16,enabled=True):
            z=model(x)
            if z.ndim==1:z=z[:,None]
            loss=F.binary_cross_entropy_with_logits(z,y)
        finite_loss=bool(torch.isfinite(loss).item())
        scaler.scale(loss).backward()
        grad_finite=True
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all(): grad_finite=False;break
        scaler.step(optimizer);scaler.update();new_scale=float(scaler.get_scale())
        delta=max_delta(before,model);did_step=delta>0
        successful+=int(did_step);skipped+=int(not did_step)
        records.append({'step':idx,'loss':float(loss.detach().cpu()),'finite_loss':finite_loss,'grad_finite':grad_finite,'scale_before':old_scale,'scale_after':new_scale,'parameter_max_abs_delta':delta,'optimizer_step_observed':did_step})
    model.eval();g2=torch.Generator(device='cpu');g2.manual_seed(99942);probe=torch.randn(2,3,384,384,generator=g2).to(device)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16): pred=model(probe).float().cpu()
    return {'model':name,'seed':seed,'records':records,'successful_steps':successful,'skipped_steps':skipped,'state_sha256':tensor_digest(model),'probe_logits':pred.reshape(-1).tolist()}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='modern5_numerical_stability_audit_v1');a=ap.parse_args()
    out=Path(a.out);out.mkdir(exist_ok=True)
    sys.path.insert(0,str(ROOT/'src'))
    from eyepacs2stage.models import build_model
    res={'audit':'MODERN5_NUMERICAL_STABILITY_V1','torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'models':{},'decision':'REVIEW_REQUIRED'}
    try:
        conv=run_once(build_model,'convnextv2_base',42,4);res['models']['convnextv2_base']={'run':conv,'pass':conv['successful_steps']>=1 and all(r['finite_loss'] for r in conv['records'])}
        for name in ['deit3_base_384','maxvit_tiny_384']:
            r1=run_once(build_model,name,42,2);torch.cuda.empty_cache();r2=run_once(build_model,name,42,2)
            p1=np.array(r1['probe_logits']);p2=np.array(r2['probe_logits']);diff=float(np.max(np.abs(p1-p2)))
            repeat={'run1':r1,'run2':r2,'probe_max_abs_diff':diff,'state_hash_equal':r1['state_sha256']==r2['state_sha256'],'pass':diff<=1e-5 and r1['successful_steps']>=1 and r2['successful_steps']>=1}
            res['models'][name]=repeat;torch.cuda.empty_cache()
        res['decision']='PASS' if res['models']['convnextv2_base']['pass'] and res['models']['deit3_base_384']['pass'] and res['models']['maxvit_tiny_384']['pass'] else 'REVIEW_REQUIRED'
    except Exception as e:
        res['decision']='FAIL';res['error']=repr(e);res['traceback']=traceback.format_exc()[-5000:]
    (out/'MODERN5_NUMERICAL_STABILITY_AUDIT.json').write_text(json.dumps(res,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(res,indent=2,allow_nan=False))
if __name__=='__main__':main()
