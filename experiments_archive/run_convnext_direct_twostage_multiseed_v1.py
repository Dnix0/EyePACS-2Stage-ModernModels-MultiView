from pathlib import Path
import json, subprocess, sys
ROOT=Path(__file__).resolve().parent
JOBS=[(task,seed) for seed in (1234,2025) for task in ('direct','stage1','stage2')]
def complete(task,seed):
 p=ROOT/f'outputs_convnext_{task}_s{seed}_recovery_full_v1'/'RUN_COMPLETE.json'
 if not p.exists():return False
 try:return json.loads(p.read_text(encoding='utf-8')).get('decision')=='PASS'
 except Exception:return False
def main():
 for task,seed in JOBS:
  if complete(task,seed):
   print(f'[SKIP COMPLETE] convnext {task} {seed}',flush=True);continue
  script=ROOT/f'run_convnext_{task}_s{seed}_recovery_full_v1.py'
  print(f'[START] convnext {task} seed={seed}',flush=True)
  subprocess.run([sys.executable,str(script)],cwd=str(ROOT),check=True)
  if not complete(task,seed):raise RuntimeError(f'Job ended without PASS: {task} seed={seed}')
  print(f'[COMPLETE] convnext {task} seed={seed}',flush=True)
 print('ALL CONVNEXT DIRECT AND TWO-STAGE MULTI-SEED JOBS COMPLETE',flush=True)
if __name__=='__main__':main()
