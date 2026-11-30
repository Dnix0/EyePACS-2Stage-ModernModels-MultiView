from pathlib import Path
import re, json, hashlib, py_compile

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'run_convnext_direct_s42_recovery_full_v1.py'
if not SRC.exists(): raise FileNotFoundError(SRC)
text=SRC.read_text(encoding='utf-8')
required=['CONVNEXT_DIRECT_S42_RECOVERY_FULL_V1','outputs_convnext_direct_s42_recovery_full_v1','warmup_epochs','patience']
missing=[x for x in required if x not in text]
if missing: raise RuntimeError(f'Direct runner lineage mismatch, missing markers: {missing}')

specs=[
 ('stage1','CONVNEXT_STAGE1_S42_RECOVERY_FULL_V1','outputs_convnext_stage1_s42_recovery_full_v1','run_convnext_stage1_s42_recovery_full_v1.py'),
 ('stage2','CONVNEXT_STAGE2_S42_RECOVERY_FULL_V1','outputs_convnext_stage2_s42_recovery_full_v1','run_convnext_stage2_s42_recovery_full_v1.py'),
]

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

created=[]
for task,protocol,outdir,name in specs:
 s=text.replace('CONVNEXT_DIRECT_S42_RECOVERY_FULL_V1',protocol)
 s=s.replace('outputs_convnext_direct_s42_recovery_full_v1',outdir)
 s=s.replace("'direct'",repr(task)).replace('"direct"',repr(task))
 # Guard against accidental alteration of the protected-test policy or training recipe.
 for marker in ['warmup_epochs','patience','head_lr','backbone_lr','bfloat16','BCEWithLogitsLoss']:
  if marker not in s: raise RuntimeError(f'{task}: missing locked marker {marker}')
 p=ROOT/name; p.write_text(s,encoding='utf-8'); py_compile.compile(str(p),doraise=True)
 created.append({'task':task,'protocol':protocol,'output_dir':outdir,'runner':name,'sha256':sha(p)})

lock={
 'decision':'LOCKED_BUILD_PASS',
 'source_runner':str(SRC),
 'source_sha256':sha(SRC),
 'seed':42,
 'common_recipe':{
   'warmup_epochs':1,'patience':10,'max_epochs':25,'batch_size':4,
   'head_lr':5e-5,'backbone_lr':5e-6,'weight_decay':1e-4,
   'precision':'bfloat16','loss':'BCEWithLogitsLoss','grad_clip':5.0,
   'threshold_rule':'validation F1-optimal, task-specific and independently selected',
   'protected_test_access':False},
 'tasks':created,
 'analysis_plan':{
   'primary_comparison':'Direct vs Hard Cascade vs pre-locked Soft Product on same direct endpoint',
   'required_diagnostics':['Stage1 referable dropouts','Oracle Stage2','Grade2 recall','patient-max recall','unilateral-positive recall','calibration','threshold plateau'],
   'forbidden':['t1xt2 post-hoc grid search','multiple soft formulas','post-hoc weights','Internal test','External holdout']}}
(ROOT/'CONVNEXT_STAGE1_STAGE2_S42_PROTOCOL_LOCK_V1.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
print(json.dumps(lock,indent=2))
