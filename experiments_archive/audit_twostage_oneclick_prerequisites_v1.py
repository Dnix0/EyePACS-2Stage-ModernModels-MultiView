from pathlib import Path
import json, hashlib, re, traceback

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_twostage_oneclick_prerequisites_v1'; OUT.mkdir(exist_ok=True)
MODELS={
 'MAXVIT':{
  'direct_runners':['run_maxvit_base384_direct_s42_b8w4_v1.py'],
  'tokens':['maxvit_base_tf_384.in21k_ft_in1k','outputs_maxvit_base384_direct_s42_b8w4_v1']},
 'SWINV2':{
  'direct_runners':['run_swinv2_base_direct_s42_b16w2_v1.py'],
  'tokens':['swinv2_base_window12to16_192to256.ms_in22k_ft_in1k','outputs_swinv2_base_direct_s42_b16w2_v1']},
}
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def snippets(text, patterns):
 lines=text.splitlines(); out=[]
 for i,line in enumerate(lines,1):
  if any(re.search(p,line,re.I) for p in patterns): out.append({'line':i,'text':line[:500]})
 return out

def main():
 r={'protocol':'TWOSTAGE_ONECLICK_PREREQUISITES_V1','decision':'FAIL','manifest':{},'models':{},'candidate_existing_twostage_files':[],'blockers':[]}
 try:
  if not MANIFEST.exists(): r['blockers'].append('MASTER_MANIFEST_MISSING')
  else:
   import pandas as pd
   d=pd.read_csv(MANIFEST,nrows=10)
   req=['stage1_target_geq1','stage2_eligible','stage2_target_geq2','direct_target_geq2']
   r['manifest']={'path':str(MANIFEST),'sha256':sha(MANIFEST),'columns':d.columns.tolist(),'required_present':{x:x in d.columns for x in req}}
   if not all(x in d.columns for x in req):r['blockers'].append('TWO_STAGE_LABEL_COLUMNS_MISSING')
  for model,cfg in MODELS.items():
   found=[]
   for n in cfg['direct_runners']:
    p=ROOT/n
    e={'path':str(p),'exists':p.exists()}
    if p.exists():
     txt=p.read_text(encoding='utf-8',errors='replace'); e.update(sha256=sha(p),size=p.stat().st_size,tokens={t:t in txt for t in cfg['tokens']},
      relevant_lines=snippets(txt,[r'SEED',r'BATCH',r'WORKERS',r'INPUT',r'lr',r'weight_decay',r'loss',r'BCE',r'target',r'label',r'split',r'checkpoint',r'resume',r'transform',r'Normalize',r'Random']))
    found.append(e)
   r['models'][model]={'direct_runner_candidates':found}
   if not any(x['exists'] for x in found):r['blockers'].append(model+'_DIRECT_RUNNER_MISSING')
  pats=['*stage1*.py','*stage2*.py','*cascade*.py','*soft_product*.py','*ordinal*.py']
  seen=set()
  for pat in pats:
   for p in ROOT.rglob(pat):
    if any(x.lower() in str(p).lower() for x in ['_abort','backup','old','package','analysis_twostage_oneclick']):continue
    if p in seen:continue
    seen.add(p);r['candidate_existing_twostage_files'].append({'path':str(p),'sha256':sha(p),'size':p.stat().st_size})
  r['decision']='PASS_TO_BUILD_ONECLICK_SEQUENTIAL_STAGE1_STAGE2' if not r['blockers'] else 'REVIEW_PREREQUISITES'
 except Exception as e:r['fatal_error']=repr(e);r['traceback']=traceback.format_exc()
 out=OUT/'TWOSTAGE_ONECLICK_PREREQUISITES_V1.json';out.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(r,ensure_ascii=False,indent=2));print('OUTPUT=',out)
if __name__=='__main__':main()
