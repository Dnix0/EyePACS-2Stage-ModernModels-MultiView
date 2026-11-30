from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys, time, traceback
from pathlib import Path

import torch


def sha256(path: Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def version(cmd):
    try:return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:return f'ERROR: {e}'


def choose_model(timm, preferred):
    available=set(timm.list_models(pretrained=False))
    for x in preferred:
        if x in available:return x,'EXACT'
    tokens=[]
    for x in preferred:
        stem=x.split('.')[0]
        tokens.extend(timm.list_models(f'*{stem}*', pretrained=False))
    tokens=sorted(set(tokens))
    return (tokens[0],'FALLBACK_DISCOVERY') if tokens else (None,'NOT_FOUND')


def smoke(timm, model_id, batch, image_size, amp, pretrained):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model=timm.create_model(model_id, pretrained=pretrained, num_classes=1).cuda().train()
    x=torch.randn(batch,3,image_size,image_size,device='cuda')
    target=torch.randint(0,2,(batch,1),device='cuda').float()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
    start=time.time()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=amp):
        logits=model(x)
        if logits.ndim==1: logits=logits[:,None]
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target)
    loss.backward(); optimizer.step(); torch.cuda.synchronize()
    return {'loss':float(loss.detach().cpu()),'seconds':time.time()-start,
            'peak_memory_gb':torch.cuda.max_memory_allocated()/1024**3,
            'parameters_m':sum(p.numel() for p in model.parameters())/1e6,
            'output_shape':list(logits.shape)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--lock',default='MODERN5_TECHNICAL_AUDIT_LOCK_V1.json');ap.add_argument('--out',default='modern5_technical_audit_v1');ap.add_argument('--pretrained',action='store_true');a=ap.parse_args()
    root=Path.cwd(); out=root/a.out;out.mkdir(exist_ok=True)
    lock_path=root/a.lock
    lock=json.loads(lock_path.read_text(encoding='utf-8'))
    result={'lock_sha256':sha256(lock_path),'python':sys.version,'platform':platform.platform(),
            'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'cuda_available':torch.cuda.is_available(),
            'nvidia_smi':version(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader']),
            'pretrained_download_test':bool(a.pretrained),'models':[]}
    if not torch.cuda.is_available():
        result['decision']='FAIL_NO_CUDA';(out/'MODERN5_TECHNICAL_AUDIT.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));return
    try:
        import timm
        result['timm']=timm.__version__
    except Exception as e:
        result['decision']='FAIL_NO_TIMM';result['error']=repr(e);(out/'MODERN5_TECHNICAL_AUDIT.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));return
    for spec in lock['models']:
        rec={'family':spec['family'],'display_name':spec['display_name'],'backend':spec['backend']}
        if spec['backend']!='timm':
            rec.update(status='DEFERRED_EXTERNAL_AUDIT',official_repo=spec.get('official_repo'))
            result['models'].append(rec);continue
        model_id,match=choose_model(timm,spec['preferred_ids']);rec.update(model_id=model_id,id_match=match)
        if not model_id:
            rec['status']='FAIL_MODEL_NOT_FOUND';result['models'].append(rec);continue
        patterns=model_id.split('.')[0]
        rec['related_installed_ids']=timm.list_models(f'*{patterns}*',pretrained=False)[:30]
        rec['batch_trials']=[]
        passed=False
        for batch in lock['batch_test_order']:
            try:
                info=smoke(timm,model_id,batch,lock['input_size'],lock['amp'],a.pretrained)
                rec['batch_trials'].append({'batch':batch,'status':'PASS',**info});rec['selected_batch']=batch;passed=True;break
            except Exception as e:
                rec['batch_trials'].append({'batch':batch,'status':'FAIL','error':repr(e),'traceback':traceback.format_exc()[-2000:]})
                torch.cuda.empty_cache()
        rec['status']='PASS' if passed else 'FAIL_ALL_BATCHES'
        result['models'].append(rec)
    timm_records=[x for x in result['models'] if x['backend']=='timm']
    result['decision']='PASS_TIMM_MODELS' if all(x['status']=='PASS' for x in timm_records) else 'REVIEW_REQUIRED'
    (out/'MODERN5_TECHNICAL_AUDIT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    rows=[]
    for x in result['models']:
        rows.append({'family':x['family'],'display_name':x['display_name'],'backend':x['backend'],'model_id':x.get('model_id',''),'status':x['status'],'selected_batch':x.get('selected_batch','')})
    import csv
    with (out/'MODERN5_TECHNICAL_AUDIT_SUMMARY.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
