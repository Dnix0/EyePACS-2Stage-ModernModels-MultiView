from __future__ import annotations
import argparse, hashlib, json, math, os, platform, sys, time, traceback
from pathlib import Path
import torch
import torch.nn.functional as F

REPO='NX-AI/vision-lstm:381ba95'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def adapt_tensor(key, value, target):
    if value.shape == target.shape: return value, 'exact'
    low=key.lower()
    if 'pos' not in low and 'position' not in low: return None, 'mismatch'
    # Official ViL2 positional embedding is NHWC: [1, H, W, C].
    if (value.ndim==4 and target.ndim==4 and
        value.shape[0]==target.shape[0] and value.shape[3]==target.shape[3]):
        old_h,old_w=value.shape[1],value.shape[2]
        new_h,new_w=target.shape[1],target.shape[2]
        x=value.permute(0,3,1,2).float()
        x=F.interpolate(x,size=(new_h,new_w),mode='bicubic',align_corners=False)
        x=x.permute(0,2,3,1).to(dtype=target.dtype)
        return x,f'interpolate_{old_h}x{old_w}_to_{new_h}x{new_w}'
    if value.ndim==3 and target.ndim==3 and value.shape[0]==target.shape[0] and value.shape[2]==target.shape[2]:
        old_n,new_n=value.shape[1],target.shape[1];old_s,new_s=int(math.sqrt(old_n)),int(math.sqrt(new_n))
        if old_s*old_s==old_n and new_s*new_s==new_n:
            x=value.reshape(value.shape[0],old_s,old_s,value.shape[2]).permute(0,3,1,2).float()
            x=F.interpolate(x,size=(new_s,new_s),mode='bicubic',align_corners=False)
            return x.permute(0,2,3,1).reshape_as(target).to(dtype=target.dtype),f'interpolate_{old_s}x{old_s}_to_{new_s}x{new_s}'
    if value.ndim==2 and target.ndim==2 and value.shape[1]==target.shape[1]:
        old_n,new_n=value.shape[0],target.shape[0];old_s,new_s=int(math.sqrt(old_n)),int(math.sqrt(new_n))
        if old_s*old_s==old_n and new_s*new_s==new_n:
            x=value.reshape(old_s,old_s,value.shape[1]).permute(2,0,1)[None]
            x=F.interpolate(x,size=(new_s,new_s),mode='bicubic',align_corners=False)
            return x[0].permute(1,2,0).reshape_as(target),f'interpolate_{old_s}x{old_s}_to_{new_s}x{new_s}'
    return None,'positional_unhandled'

def build_models(force_reload=False):
    source=torch.hub.load(REPO,'vil2-tiny',pretrained=True,trust_repo=True,force_reload=force_reload)
    target=torch.hub.load(REPO,'VisionLSTM2',trust_repo=True,force_reload=False,
        dim=192,depth=12,patch_size=16,input_shape=(3,384,384),output_shape=(1,),drop_path_rate=0.05,
        legacy_norm=True,pooling='bilateral_flatten',conv_kind='2d',conv_kernel_size=3,norm_bias=True,proj_bias=True)
    return source,target

def transfer(source,target):
    src=source.state_dict();dst=target.state_dict();load={};audit=[];bad=[]
    for k,t in dst.items():
        if k not in src:
            audit.append({'key':k,'action':'target_only'});continue
        if k.startswith('head.') or '.head.' in k:
            audit.append({'key':k,'action':'exclude_classifier_head','source_shape':list(src[k].shape),'target_shape':list(t.shape)});continue
        v,action=adapt_tensor(k,src[k],t)
        if v is None:
            bad.append({'key':k,'source_shape':list(src[k].shape),'target_shape':list(t.shape),'reason':action})
        else:
            load[k]=v;audit.append({'key':k,'action':action,'shape':list(t.shape)})
    if bad: raise RuntimeError('Unapproved mismatches: '+json.dumps(bad[:20]))
    missing,unexpected=target.load_state_dict(load,strict=False)
    allowed_missing=[k for k in missing if k.startswith('head.') or '.head.' in k]
    disallowed=[k for k in missing if k not in allowed_missing]
    if disallowed or unexpected: raise RuntimeError(f'disallowed missing={disallowed}, unexpected={unexpected}')
    return audit,missing,unexpected

def smoke(model,batch):
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();model=model.cuda().train()
    x=torch.randn(batch,3,384,384,device='cuda');y=torch.randint(0,2,(batch,1),device='cuda').float()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5);opt.zero_grad(set_to_none=True);start=time.time()
    with torch.autocast('cuda',dtype=torch.float16):
        z=model(x)
        if z.ndim==1:z=z[:,None]
        loss=F.binary_cross_entropy_with_logits(z,y)
    loss.backward();opt.step();torch.cuda.synchronize()
    return {'loss':float(loss.detach()),'seconds':time.time()-start,'peak_memory_gb':torch.cuda.max_memory_allocated()/1024**3,'output_shape':list(z.shape),'parameters_m':sum(p.numel() for p in model.parameters())/1e6}

def roundtrip(model,out):
    model=model.cpu().eval();x=torch.randn(1,3,384,384)
    with torch.no_grad():a=model(x).detach().clone()
    ck=out/'VISIONLSTM2_TINY_384_BINARY_ROUNDTRIP.pt';torch.save({'model':model.state_dict(),'input_shape':[3,384,384],'output_shape':[1]},ck)
    _,clone=build_models(False);state=torch.load(ck,map_location='cpu');clone.load_state_dict(state['model']);clone.eval()
    with torch.no_grad():b=clone(x)
    diff=float((a-b).abs().max());return {'checkpoint':str(ck),'checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'max_abs_diff':diff,'pass':diff<=1e-6}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='visionlstm2_tiny_audit_v1');a=ap.parse_args();out=Path(a.out);out.mkdir(exist_ok=True)
    lock=Path('VISIONLSTM2_TINY_AUDIT_LOCK_V1.json')
    res={'audit':'VISIONLSTM2_TINY_384_AUDIT_V1_1','repo':REPO,'platform':platform.platform(),'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'lock_sha256':sha(lock) if lock.exists() else None,'batch_trials':[]}
    try:
        source,target=build_models(False);audit,missing,unexpected=transfer(source,target)
        res['transfer']={'source_parameters_m':sum(p.numel() for p in source.parameters())/1e6,'target_parameters_m':sum(p.numel() for p in target.parameters())/1e6,'actions':audit,'missing_after_load':missing,'unexpected_after_load':unexpected}
        del source
        passed=False
        for batch in [4,2,1]:
            try:res['batch_trials'].append({'batch':batch,'status':'PASS',**smoke(target,batch)});res['selected_batch']=batch;passed=True;break
            except Exception as e:res['batch_trials'].append({'batch':batch,'status':'FAIL','error':repr(e),'traceback':traceback.format_exc()[-2500:]});torch.cuda.empty_cache()
        if not passed:raise RuntimeError('All batches failed')
        res['roundtrip']=roundtrip(target,out)
        if not res['roundtrip']['pass']:raise RuntimeError('Checkpoint roundtrip mismatch')
        res['decision']='PASS'
    except Exception as e:
        res['decision']='FAIL_RETURN_TO_VMAMBA';res['error']=repr(e);res['traceback']=traceback.format_exc()[-5000:]
    (out/'VISIONLSTM2_TINY_AUDIT.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in res.items() if k!='transfer'},indent=2))
if __name__=='__main__':main()
