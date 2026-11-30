from __future__ import annotations
import json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RUNNER=ROOT/'scripts'/'train'/'run_baseline.py'
OUT=ROOT/'outputs_modern5_direct_s42_v1'
MODELS=['convnextv2_base','deit3_base_384','swinv2_base_384','maxvit_tiny_384','visionlstm2_tiny_384']

def completed(run_dir:Path)->bool:
    p=run_dir/'RUN_COMPLETE.json'
    if not p.exists(): return False
    try: return json.loads(p.read_text(encoding='utf-8')).get('decision')=='PASS'
    except Exception: return False

def main():
    if not RUNNER.exists(): raise FileNotFoundError(RUNNER)
    OUT.mkdir(exist_ok=True)
    for model in MODELS:
        run_dir=OUT/f'{model}_direct_S42'
        if completed(run_dir):
            print(f'[SKIP COMPLETE] {model}',flush=True);continue
        cmd=[sys.executable,str(RUNNER),'--model',model,'--task','direct','--seed','42','--epochs','25','--batch-size','4','--workers','4','--lr','5e-5','--patience','10','--output-root',str(OUT)]
        last=run_dir/'last.pth'
        if last.exists():
            cmd += ['--resume',str(last)]
            print(f'[RESUME] {model} from {last}',flush=True)
        else: print(f'[START] {model}',flush=True)
        subprocess.run(cmd,cwd=ROOT,check=True)
    (OUT/'MODERN5_DIRECT_S42_ALL_COMPLETE.json').write_text(json.dumps({'decision':'PASS','models':MODELS},indent=2),encoding='utf-8')
    print('[PASS] Modern-5 Direct Seed42 completed.',flush=True)
if __name__=='__main__': main()
