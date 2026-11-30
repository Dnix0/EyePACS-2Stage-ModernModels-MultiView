from pathlib import Path
import json, hashlib, re, sys, datetime
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_maxvit_joint_3state_aux_preflight_v1'
OUT.mkdir(exist_ok=True)
runner=ROOT/'run_maxvit_joint_cumulative_ordinal_s42_v1.py'
manifest=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
res={'protocol':'MAXVIT_JOINT_3STATE_AUX_PREFLIGHT_V1','created_utc':datetime.datetime.utcnow().isoformat()+'Z','internal_access':False,'external_access':False,'files':{},'checks':{},'blockers':[]}
def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
for name,p in [('joint_runner',runner),('manifest',manifest)]:
 res['files'][name]={'path':str(p),'exists':p.exists()}
 if p.exists(): res['files'][name].update({'sha256':sha(p),'size':p.stat().st_size})
 else: res['blockers'].append(f'MISSING_{name.upper()}')
if runner.exists():
 t=runner.read_text(encoding='utf-8',errors='replace')
 checks={
 'maxvit_model':'maxvit_base_tf_384.in21k_ft_in1k' in t,
 'seed42':bool(re.search(r'\bSEED\s*=\s*42\b',t)),
 'batch8':bool(re.search(r'\bBATCH\s*=\s*8\b',t)),
 'workers4':bool(re.search(r'\bWORKERS\s*=\s*4\b',t)),
 'size384':bool(re.search(r'\b(?:SIZE|INPUT)\s*=\s*384\b',t)),
 'head_ge1':'head_ge1' in t,
 'head_gap':'head_gap' in t,
 'softplus':'softplus' in t,
 'resume_last_pth':'last.pth' in t,
 'best_f1':'best_f1' in t,
 }
 res['checks'].update(checks)
 for k,v in checks.items():
  if not v: res['blockers'].append('MISSING_TOKEN_'+k.upper())
if manifest.exists():
 import csv
 with open(manifest,encoding='utf-8-sig',newline='') as f:
  r=csv.reader(f); header=next(r)
 req=['dr_grade','stage1_target_geq1','direct_target_geq2']
 res['checks']['manifest_columns']={x:(x in header) for x in req}
 for x in req:
  if x not in header: res['blockers'].append('MISSING_MANIFEST_COLUMN_'+x.upper())
res['planned_change']={
 'add_head':'3-state logits: Grade 0 / Grade 1 / Grade 2+',
 'loss':'BCE(ge1)+BCE(ge2)+CE(3-state), weights 1:1:1',
 'primary_checkpoint':'Validation ge2 F1',
 'protected_splits':'Internal and External not accessed',
 'forbidden':['lambda search','threshold grid','weight search','multiple simultaneous method changes']
}
res['decision']='PASS_TO_MAXVIT_JOINT_3STATE_AUX_S42_BUILD' if not res['blockers'] else 'REVIEW_PREFLIGHT_BLOCKERS'
out=OUT/'MAXVIT_JOINT_3STATE_AUX_PREFLIGHT_V1.json'; out.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(res,ensure_ascii=False,indent=2)); print('OUTPUT=',out)
