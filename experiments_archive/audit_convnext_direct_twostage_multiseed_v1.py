from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent
M=ROOT/'data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def main():
 r={'protocol':'CONVNEXT_DIRECT_TWOSTAGE_MULTISEED_PREREQUISITES_V1','decision':'FAIL','blockers':[],'jobs':[]}
 if not M.exists():r['blockers'].append('MASTER_MANIFEST_MISSING')
 else:r['manifest']={'path':str(M),'sha256':sha(M)}
 for seed in (1234,2025):
  for task in ('direct','stage1','stage2'):
   script=ROOT/f'run_convnext_{task}_s{seed}_recovery_full_v1.py';out=ROOT/f'outputs_convnext_{task}_s{seed}_recovery_full_v1'
   if not script.exists():r['blockers'].append(f'SCRIPT_MISSING:{script.name}')
   r['jobs'].append({'task':task,'seed':seed,'script':script.name,'output':str(out)})
 for rel in ['src/eyepacs2stage/manifest.py','src/eyepacs2stage/dataset.py','src/eyepacs2stage/transforms.py','src/eyepacs2stage/models.py','src/eyepacs2stage/reproducibility.py','src/eyepacs2stage/sampling.py']:
  if not (ROOT/rel).exists():r['blockers'].append(f'PROJECT_MODULE_MISSING:{rel}')
 r['decision']='PASS_TO_RUN' if not r['blockers'] else 'REVIEW_PREREQUISITES'
 (ROOT/'CONVNEXT_DIRECT_TWOSTAGE_MULTISEED_PREREQUISITES_V1.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
 print(json.dumps(r,indent=2));sys.exit(0 if not r['blockers'] else 1)
if __name__=='__main__':main()
