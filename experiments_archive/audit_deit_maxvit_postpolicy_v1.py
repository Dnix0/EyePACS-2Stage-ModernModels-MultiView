from __future__ import annotations
import hashlib,json,random,sys,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent

def seed_all(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def digest(m):
 h=hashlib.sha256()
 for p in m.parameters():h.update(p.detach().float().cpu().numpy().tobytes())
 return h.hexdigest()
def run(build_model,name):
 seed_all(42);m=build_model(name,True).cuda().train();opt=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=1e-4);sc=torch.amp.GradScaler('cuda',init_scale=32768.0)
 g=torch.Generator().manual_seed(7042); rec=[]
 for i in range(3):
  x=torch.randn(4,3,384,384,generator=g).cuda();y=torch.tensor([[0.],[1.],[0.],[1.]],device='cuda');before=next(p for p in m.parameters() if p.requires_grad).detach().clone();opt.zero_grad(set_to_none=True);old=float(sc.get_scale())
  with torch.autocast('cuda',dtype=torch.float16):
   z=m(x);z=z[:,None] if z.ndim==1 else z;loss=F.binary_cross_entropy_with_logits(z,y)
  sc.scale(loss).backward();gf=all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None);sc.step(opt);sc.update();delta=float((next(p for p in m.parameters() if p.requires_grad).detach()-before).abs().max())
  rec.append({'step':i,'loss':float(loss),'grad_finite':gf,'scale_before':old,'scale_after':float(sc.get_scale()),'optimizer_step_observed':delta>0,'parameter_delta':delta})
 m.eval();pg=torch.Generator().manual_seed(99942);x=torch.randn(2,3,384,384,generator=pg).cuda()
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):p=m(x).float().cpu().reshape(-1).tolist()
 return {'records':rec,'successful_steps':sum(r['optimizer_step_observed'] for r in rec),'state_sha256':digest(m),'probe_logits':p}
def main():
 torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
 sys.path.insert(0,str(ROOT/'src'));from eyepacs2stage.models import build_model
 out=ROOT/'modern5_postpolicy_audit_v1';out.mkdir(exist_ok=True);res={'audit':'MODERN5_POSTPOLICY_V1','policy':{'grad_scaler_init':32768.0,'flash_sdp':False,'mem_efficient_sdp':False,'math_sdp':True},'models':{},'decision':'FAIL'}
 try:
  for n in ['deit3_base_384','maxvit_tiny_384']:
   a=run(build_model,n);torch.cuda.empty_cache();b=run(build_model,n);d=float(np.max(np.abs(np.array(a['probe_logits'])-np.array(b['probe_logits']))));res['models'][n]={'run1':a,'run2':b,'probe_max_abs_diff':d,'state_hash_equal':a['state_sha256']==b['state_sha256'],'pass':d<=1e-5 and a['successful_steps']>=1 and b['successful_steps']>=1};torch.cuda.empty_cache()
  res['decision']='PASS' if all(x['pass'] for x in res['models'].values()) else 'REVIEW_REQUIRED'
 except Exception as e:res['error']=repr(e);res['traceback']=traceback.format_exc()[-5000:]
 (out/'MODERN5_POSTPOLICY_AUDIT.json').write_text(json.dumps(res,indent=2),encoding='utf-8');print(json.dumps(res,indent=2))
if __name__=='__main__':main()
