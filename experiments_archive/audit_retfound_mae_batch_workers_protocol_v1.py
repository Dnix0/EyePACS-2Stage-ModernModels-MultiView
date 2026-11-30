import argparse, gc, hashlib, json, math, os, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT / 'third_party' / 'RETFound_official'
CKPT = ROOT / 'pretrained_weights' / 'RETFound_mae_natureCFP' / 'RETFound_mae_natureCFP.pth'
MANIFEST = ROOT / 'data' / 'manifests' / 'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT = ROOT / 'analysis_retfound_mae_batch_workers_protocol_v1'
OUT.mkdir(exist_ok=True)

BATCHES = [4, 8, 12, 16]
WORKERS = [0, 2, 4, 8]
WARMUP_STEPS = 8
MEASURE_STEPS = 30
LOADER_BATCHES = 100
REPEATS = 3


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''): h.update(b)
    return h.hexdigest()


def parse_path(row):
    for c in ['image_path','cached_path','path','filepath','file_path']:
        if c in row and str(row[c]).strip() and str(row[c]).lower()!='nan':
            p=Path(str(row[c]))
            if not p.is_absolute(): p=ROOT/p
            return p
    raise KeyError('No usable image path column')


def build_model():
    import torch, types
    sys.path.insert(0,str(REPO))
    import models_vit
    from util.pos_embed import interpolate_pos_embed
    model=models_vit.__dict__['RETFound_mae'](img_size=224,num_classes=1,drop_path_rate=0.2,global_pool=True)
    ck=torch.load(CKPT,map_location='cpu',weights_only=False)
    state={k:v for k,v in ck['model'].items() if not (k=='mask_token' or k.startswith('decoder_'))}
    interpolate_pos_embed(model,state)
    model.load_state_dict(state,strict=False)
    def compat_forward(self,x):
        feat=self.forward_features(x)
        if feat.ndim==3:
            feat=feat[:,0,:] if feat.shape[1]==1 else feat.mean(dim=1)
        out=self.head(feat)
        return out.unsqueeze(-1) if out.ndim==1 else out
    model.forward=types.MethodType(compat_forward,model)
    return model


def child_batch(batch):
    import torch
    rec={'batch_size':batch}
    try:
        torch.manual_seed(2026); torch.cuda.manual_seed_all(2026)
        model=build_model().cuda().train()
        opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.05)
        criterion=torch.nn.BCEWithLogitsLoss()
        times=[]; losses=[]
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        for step in range(WARMUP_STEPS+MEASURE_STEPS):
            x=torch.randn(batch,3,224,224,device='cuda')
            y=torch.randint(0,2,(batch,1),device='cuda',dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); t=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(x); loss=criterion(logits,y)
            loss.backward()
            finite=bool(torch.isfinite(loss).all().item()) and all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())
            if not finite: raise RuntimeError('non-finite loss or gradients')
            opt.step(); torch.cuda.synchronize()
            dt=time.perf_counter()-t
            if step>=WARMUP_STEPS: times.append(dt); losses.append(float(loss.item()))
            del x,y,logits,loss
        import numpy as np
        rec.update(status='PASS',step_sec_median=float(np.median(times)),step_sec_mean=float(np.mean(times)),step_sec_std=float(np.std(times,ddof=1)),images_per_sec=float(batch/np.mean(times)),peak_allocated_gb=float(torch.cuda.max_memory_allocated()/1024**3),peak_reserved_gb=float(torch.cuda.max_memory_reserved()/1024**3),vram_fraction=float(torch.cuda.max_memory_allocated()/torch.cuda.get_device_properties(0).total_memory),loss_last=losses[-1])
    except torch.cuda.OutOfMemoryError as e:
        rec.update(status='OOM',error=str(e))
    except Exception as e:
        rec.update(status='ERROR',error=repr(e),traceback=traceback.format_exc())
    print(json.dumps(rec))


def child_loader(batch,workers,repeat):
    import pandas as pd
    import torch
    from PIL import Image
    from torchvision import transforms
    class DS(torch.utils.data.Dataset):
        def __init__(self,df): self.df=df.reset_index(drop=True)
        def __len__(self): return len(self.df)
        def __getitem__(self,i):
            r=self.df.iloc[i]; p=parse_path(r)
            im=Image.open(p).convert('RGB')
            return tfm(im)
    rec={'batch_size':batch,'workers':workers,'repeat':repeat}
    try:
        d=pd.read_csv(MANIFEST)
        split_col='split' if 'split' in d.columns else 'set'
        d=d[d[split_col].astype(str).str.lower().isin(['train','training'])].copy()
        if len(d)==0: raise RuntimeError('No train rows in manifest')
        tfm=transforms.Compose([transforms.RandomResizedCrop(224,scale=(0.8,1.0),interpolation=transforms.InterpolationMode.BICUBIC),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))])
        ds=DS(d)
        kwargs=dict(batch_size=batch,shuffle=True,num_workers=workers,pin_memory=True,drop_last=True)
        if workers>0: kwargs.update(persistent_workers=True,prefetch_factor=2)
        t0=time.perf_counter(); loader=torch.utils.data.DataLoader(ds,**kwargs); it=iter(loader); startup=time.perf_counter()-t0
        times=[]; images=0
        for j in range(LOADER_BATCHES+10):
            t=time.perf_counter(); x=next(it); dt=time.perf_counter()-t
            if j>=10: times.append(dt); images+=len(x)
        import numpy as np
        rec.update(status='PASS',startup_sec=startup,steady_batch_sec_median=float(np.median(times)),steady_batch_sec_mean=float(np.mean(times)),images_per_sec=float(images/sum(times)),images=images,batches=len(times))
    except StopIteration:
        rec.update(status='ERROR',error='dataset exhausted before required batches')
    except Exception as e:
        rec.update(status='ERROR',error=repr(e),traceback=traceback.format_exc())
    print(json.dumps(rec))


def run_child(args):
    if args.mode=='batch': child_batch(args.batch)
    else: child_loader(args.batch,args.workers,args.repeat)


def parent():
    import pandas as pd
    audit={'protocol':'RETFOUND_MAE_NATURECFP_BATCH_WORKERS_PROTOCOL_AUDIT_V1','checkpoint_sha256':sha256(CKPT),'official_commit':'ae9a9ecf37857cf47b8aa9f87cd6f710d75db287','input_size':224,'precision':'BF16 autocast','optimizer':'AdamW','batch_candidates':BATCHES,'worker_candidates':WORKERS,'batch_results':[],'worker_raw':[]}
    for b in BATCHES:
        cp=subprocess.run([sys.executable,__file__,'--mode','batch','--batch',str(b)],capture_output=True,text=True)
        lines=[x for x in cp.stdout.splitlines() if x.strip().startswith('{')]
        audit['batch_results'].append(json.loads(lines[-1]) if lines else {'batch_size':b,'status':'SUBPROCESS_ERROR','stdout':cp.stdout,'stderr':cp.stderr})
    passed=[r for r in audit['batch_results'] if r.get('status')=='PASS' and r.get('vram_fraction',1)<=0.90]
    if not passed: raise RuntimeError('No valid batch candidate')
    max_ips=max(r['images_per_sec'] for r in passed)
    knee=min((r for r in passed if r['images_per_sec']>=0.97*max_ips),key=lambda r:(r['peak_allocated_gb'],r['batch_size']))
    candidate_batch=knee['batch_size']
    for b in sorted(set([4,candidate_batch])):
        for w in WORKERS:
            for rep in range(REPEATS):
                cp=subprocess.run([sys.executable,__file__,'--mode','loader','--batch',str(b),'--workers',str(w),'--repeat',str(rep)],capture_output=True,text=True)
                lines=[x for x in cp.stdout.splitlines() if x.strip().startswith('{')]
                audit['worker_raw'].append(json.loads(lines[-1]) if lines else {'batch_size':b,'workers':w,'repeat':rep,'status':'SUBPROCESS_ERROR','stdout':cp.stdout,'stderr':cp.stderr})
    raw=pd.DataFrame(audit['worker_raw']); raw.to_csv(OUT/'worker_benchmark_raw.csv',index=False)
    ok=raw[raw.status=='PASS'].copy()
    summary=ok.groupby(['batch_size','workers'],as_index=False).agg(loader_ips_mean=('images_per_sec','mean'),loader_ips_std=('images_per_sec','std'),startup_sec_mean=('startup_sec','mean'))
    summary.to_csv(OUT/'worker_benchmark_summary.csv',index=False)
    gpu_ips=next(r['images_per_sec'] for r in passed if r['batch_size']==candidate_batch)
    c=summary[summary.batch_size==candidate_batch].copy(); c['supply_ratio']=c.loader_ips_mean/gpu_ips
    sufficient=c[c.supply_ratio>=2.0]
    selected_workers=int((sufficient if len(sufficient) else c).sort_values(['workers']).iloc[0].workers)
    audit['recommendation']={'candidate_batch':candidate_batch,'candidate_workers':selected_workers,'rule':'batch within 97% of maximum measured GPU throughput with lowest peak VRAM; then smallest workers supplying at least 2x GPU throughput','requires_seed42_full_validation':True,'do_not_change_lr_or_recipe_simultaneously':True}
    audit['decision']='PASS_TO_SEED42_PROTOCOL_LOCK'
    (OUT/'batch_benchmark.csv').write_text(pd.DataFrame(audit['batch_results']).to_csv(index=False),encoding='utf-8')
    (OUT/'RETFOUND_MAE_BATCH_WORKERS_PROTOCOL_AUDIT.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(audit,indent=2,ensure_ascii=False)); print('OUTPUT=',OUT)

if __name__=='__main__':
    import multiprocessing as mp
    mp.freeze_support()
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['parent','batch','loader'],default='parent'); ap.add_argument('--batch',type=int,default=4); ap.add_argument('--workers',type=int,default=0); ap.add_argument('--repeat',type=int,default=0); a=ap.parse_args()
    run_child(a) if a.mode!='parent' else parent()
