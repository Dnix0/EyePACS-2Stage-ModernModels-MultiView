from __future__ import annotations
import argparse, json, shutil, subprocess, sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]

def run(cmd):
    print('>',subprocess.list2cmdline(cmd)); subprocess.run(cmd,cwd=ROOT,check=True)

def state(path):
    return torch.load(path,map_location='cpu',weights_only=False)

def nested_equal(a,b,path='root'):
    if isinstance(a,torch.Tensor):
        if not torch.equal(a,b): raise AssertionError(f'Tensor mismatch at {path}')
    elif isinstance(a,dict):
        if a.keys()!=b.keys(): raise AssertionError(f'Key mismatch at {path}')
        for k in a:nested_equal(a[k],b[k],f'{path}.{k}')
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise AssertionError(f'Length mismatch at {path}')
        for i,(x,y) in enumerate(zip(a,b)):nested_equal(x,y,f'{path}[{i}]')
    elif isinstance(a,float):
        if a!=b:raise AssertionError(f'Float mismatch at {path}: {a} != {b}')
    elif a!=b:raise AssertionError(f'Mismatch at {path}: {a!r} != {b!r}')

def main():
 p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=8); p.add_argument('--path-root',default=None); args=p.parse_args()
 py=sys.executable; script=str(ROOT/'scripts/train/run_baseline.py'); base=['--model','densenet121','--task','direct','--seed','42','--epochs','2','--batch-size','4','--workers',str(args.workers),'--smoke-train-rows','64','--smoke-val-rows','32','--no-pretrained']
 if args.path_root: base += ['--path-root',args.path_root]
 cont=ROOT/'outputs_resume_test/continuous'; resumed=ROOT/'outputs_resume_test/resumed'; shutil.rmtree(ROOT/'outputs_resume_test',ignore_errors=True)
 run([py,script,*base,'--output-root',str(cont)])
 run([py,script,*base,'--output-root',str(resumed),'--stop-after-epoch','0'])
 ck=resumed/'densenet121_direct_S42/last.pth'
 run([py,script,*base,'--output-root',str(resumed),'--resume',str(ck)])
 a=state(cont/'densenet121_direct_S42/last.pth'); b=state(resumed/'densenet121_direct_S42/last.pth')
 nested_equal(a['model_state'],b['model_state'],'model_state'); nested_equal(a['optimizer_state'],b['optimizer_state'],'optimizer_state'); nested_equal(a['scheduler_state'],b['scheduler_state'],'scheduler_state'); nested_equal(a['history'],b['history'],'history'); nested_equal(a['best_metrics'],b['best_metrics'],'best_metrics')
 report={'decision':'PASS','workers':args.workers,'message':'Continuous and interrupted-resumed 2-epoch runs are exactly equal for model, optimizer, scheduler, history, and best metrics.'}
 (ROOT/'outputs_resume_test/RESUME_EQUIVALENCE.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
if __name__=='__main__':main()
