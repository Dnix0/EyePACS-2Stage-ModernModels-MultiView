from __future__ import annotations
import argparse, hashlib, json, platform, subprocess, sys, time, traceback
from pathlib import Path
import torch

PREFERRED = {
    'ConvNeXt V2-Base': [
        'convnextv2_base.fcmae_ft_in22k_in1k_384',
        'convnextv2_base.fcmae_ft_in22k_in1k',
        'convnextv2_base'
    ],
    'DeiT III-Base/16 384': [
        'deit3_base_patch16_384.fb_in22k_ft_in1k',
        'deit3_base_patch16_384.fb_in1k',
        'deit3_base_patch16_384'
    ],
    'Swin Transformer V2-Base 384': [
        'swinv2_base_window12to24_192to384.ms_in22k_ft_in1k',
        'swinv2_base_window12to24_192to384.ms_in1k',
        'swinv2_base_window12_192.ms_in22k_ft_in1k',
        'swinv2_base_window12_192'
    ],
    'MaxViT-Tiny 384': [
        'maxvit_tiny_tf_384.in1k',
        'maxvit_tiny_tf_384'
    ],
}

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def nvidia():
    try:return subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
    except Exception as e:return repr(e)

def choose(timm, candidates):
    tagged=set(timm.list_models(pretrained=True, include_tags=True))
    all_ids=set(timm.list_models(pretrained=False, include_tags=True))
    for c in candidates:
        if c in tagged:return c,'EXACT_PRETRAINED_TAG'
    for c in candidates:
        if c in all_ids:return c,'EXACT_ARCHITECTURE_ONLY'
    return None,'NOT_FOUND'

def trial(timm, model_id, batch, image_size, pretrained):
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    kwargs={'pretrained':pretrained,'num_classes':1}
    if model_id.startswith('swinv2_base_window12_192'):
        kwargs['img_size']=image_size
    model=timm.create_model(model_id,**kwargs).cuda().train()
    x=torch.randn(batch,3,image_size,image_size,device='cuda')
    y=torch.randint(0,2,(batch,1),device='cuda').float()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5)
    start=time.time();opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16):
        z=model(x)
        if z.ndim==1:z=z[:,None]
        loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
    loss.backward();opt.step();torch.cuda.synchronize()
    return {'loss':float(loss.detach()),'seconds':time.time()-start,'peak_memory_gb':torch.cuda.max_memory_allocated()/1024**3,'parameters_m':sum(p.numel() for p in model.parameters())/1e6,'output_shape':list(z.shape)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='modern5_pretrained_audit_v2');ap.add_argument('--no-pretrained',action='store_true');a=ap.parse_args()
    import timm
    out=Path(a.out);out.mkdir(exist_ok=True)
    pretrained=not a.no_pretrained
    res={'audit_version':'V2','purpose':'Exact tagged pretrained ID, 384 input, AMP backward, and batch audit','python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'gpu':nvidia(),'timm':timm.__version__,'pretrained':pretrained,'models':[]}
    for name,cands in PREFERRED.items():
        mid,match=choose(timm,cands);rec={'display_name':name,'preferred_ids':cands,'model_id':mid,'id_match':match,'batch_trials':[]}
        if not mid:
            rec['status']='FAIL_MODEL_NOT_FOUND';res['models'].append(rec);continue
        for batch in [4,2,1]:
            try:
                info=trial(timm,mid,batch,384,pretrained);rec['batch_trials'].append({'batch':batch,'status':'PASS',**info});rec['selected_batch']=batch;rec['status']='PASS';break
            except Exception as e:
                rec['batch_trials'].append({'batch':batch,'status':'FAIL','error':repr(e),'traceback':traceback.format_exc()[-2500:]});torch.cuda.empty_cache()
        if 'status' not in rec:rec['status']='FAIL_ALL_BATCHES'
        res['models'].append(rec)
    res['decision']='PASS' if all(x['status']=='PASS' for x in res['models']) else 'REVIEW_REQUIRED'
    path=out/'MODERN5_PRETRAINED_AUDIT_V2.json';path.write_text(json.dumps(res,indent=2),encoding='utf-8')
    import csv
    rows=[{'display_name':x['display_name'],'model_id':x.get('model_id',''),'id_match':x.get('id_match',''),'status':x['status'],'selected_batch':x.get('selected_batch','')} for x in res['models']]
    with (out/'MODERN5_PRETRAINED_AUDIT_V2_SUMMARY.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(json.dumps(res,indent=2))
if __name__=='__main__':main()
