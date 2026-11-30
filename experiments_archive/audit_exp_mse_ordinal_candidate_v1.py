from pathlib import Path
import subprocess, json, hashlib, re, shutil, sys, datetime, ast
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_exp_mse_ordinal_candidate_v1'; OUT.mkdir(exist_ok=True)
VENDOR=ROOT/'vendor'/'Ordinal-DR-Grading'
REPO='https://github.com/Trustworthy-AI-UU-NKI/Ordinal-DR-Grading.git'
CURRENT=ROOT/'run_maxvit_joint_3state_aux_s42_v1.py'
MANIFEST=ROOT/'data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
res={'protocol':'EXP_MSE_ORDINAL_CANDIDATE_AUDIT_V1','created_utc':datetime.datetime.utcnow().isoformat()+'Z','decision':'FAIL','repo_url':REPO,'protected_internal_access':False,'protected_external_access':False,'blockers':[],'warnings':[]}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def run(cmd,cwd=None):
 return subprocess.run(cmd,cwd=cwd,text=True,capture_output=True,timeout=180)
# Current lineage
for label,p in [('current_runner',CURRENT),('manifest',MANIFEST)]:
 res[label]={'path':str(p),'exists':p.exists()}
 if p.exists():res[label].update(sha256=sha(p),size=p.stat().st_size)
 else:res['blockers'].append('MISSING_'+label.upper())
# clone/update official repository
VENDOR.parent.mkdir(exist_ok=True)
if not VENDOR.exists():
 r=run(['git','clone','--depth','1',REPO,str(VENDOR)])
 res['git_clone']={'returncode':r.returncode,'stdout_tail':r.stdout[-1000:],'stderr_tail':r.stderr[-1000:]}
 if r.returncode!=0:res['blockers'].append('OFFICIAL_REPO_CLONE_FAILED')
else:
 r=run(['git','pull','--ff-only'],cwd=VENDOR)
 res['git_update']={'returncode':r.returncode,'stdout_tail':r.stdout[-1000:],'stderr_tail':r.stderr[-1000:]}
 if r.returncode!=0:res['warnings'].append('REPO_UPDATE_FAILED_USING_EXISTING_COPY')
if VENDOR.exists():
 commit=run(['git','rev-parse','HEAD'],cwd=VENDOR)
 res['official_repo_commit']=commit.stdout.strip() if commit.returncode==0 else None
 candidates=list(VENDOR.rglob('losses.py'))+list(VENDOR.rglob('*loss*.py'))
 hits=[]
 for p in sorted(set(candidates)):
  txt=p.read_text(encoding='utf-8',errors='replace')
  if re.search(r'exp[_ ]?MSE|expectation.*MSE|lambda',txt,re.I):
   lines=txt.splitlines(); sel=[]
   for i,line in enumerate(lines,1):
    if re.search(r'exp[_ ]?MSE|expectation|lambda|softmax|mse',line,re.I):sel.append({'line':i,'text':line[:500]})
   hits.append({'path':str(p.relative_to(VENDOR)),'sha256':sha(p),'selected_lines':sel[:160]})
 res['official_loss_candidates']=hits
 if not hits:res['blockers'].append('EXP_MSE_IMPLEMENTATION_NOT_FOUND')
 # configs and references to lambda
 configs=[]
 for p in list(VENDOR.rglob('*.yaml'))+list(VENDOR.rglob('*.yml'))+list(VENDOR.rglob('*.py')):
  txt=p.read_text(encoding='utf-8',errors='replace')
  if re.search(r'exp_MSE|lambda',txt,re.I):
   sl=[]
   for i,line in enumerate(txt.splitlines(),1):
    if re.search(r'exp_MSE|lambda',line,re.I):sl.append({'line':i,'text':line[:500]})
   if sl:configs.append({'path':str(p.relative_to(VENDOR)),'sha256':sha(p),'selected_lines':sl[:80]})
 res['lambda_and_config_candidates']=configs[:80]
 # license
 lic=next((p for p in [VENDOR/'LICENSE',VENDOR/'LICENSE.md',VENDOR/'license'] if p.exists()),None)
 res['license']={'found':bool(lic),'path':str(lic.relative_to(VENDOR)) if lic else None,'sha256':sha(lic) if lic else None}
 if not lic:res['warnings'].append('LICENSE_FILE_NOT_FOUND_REVIEW_BEFORE_CODE_REUSE')
res['planned_experiment_if_pass']={
 'shared_backbone':'MaxViT Base 384 official Seed42 protocol unchanged',
 'heads':['P(Grade>=1)','P(Grade>=2), monotonic','5-grade logits 0/1/2/3/4'],
 'loss':'BCE(ge1)+BCE(ge2)+official exp_MSE(5-grade)',
 'primary_checkpoint':'Validation ge2 F1',
 'secondary_gates':['Grade 1 F1','Grade 1->0','Grade 2+ downgrade','Macro F1','QWK'],
 'forbidden':['lambda search','loss weight search','threshold grid','Internal/External access']
}
res['decision']='PASS_TO_LOCK_OFFICIAL_EXP_MSE_DEFAULT' if not res['blockers'] else 'REVIEW_AUDIT_BLOCKERS'
out=OUT/'EXP_MSE_ORDINAL_CANDIDATE_AUDIT_V1.json';out.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(res,ensure_ascii=False,indent=2));print('OUTPUT=',out)
