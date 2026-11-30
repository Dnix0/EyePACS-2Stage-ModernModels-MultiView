from pathlib import Path
import argparse,json,hashlib,pandas as pd
ROOT=Path(__file__).resolve().parent;M=ROOT/'data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
def sha(p):
 h=hashlib.sha256();
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--models',nargs='+',default=['maxvit','swinv2']);ap.add_argument('--seeds',nargs='+',type=int,default=[1234,2025]);ap.add_argument('--model-config');a=ap.parse_args();r={'protocol':'TWOSTAGE_MULTISEED_PREREQUISITES_V2','decision':'FAIL','blockers':[],'jobs':[]}
 if not M.exists():r['blockers'].append('MASTER_MANIFEST_MISSING')
 else:
  d=pd.read_csv(M);req=['patient_id','eye','dr_grade','split','stage1_target_geq1','stage2_eligible','stage2_target_geq2','direct_target_geq2'];missing=[x for x in req if x not in d.columns];r['manifest']={'path':str(M),'sha256':sha(M),'n':len(d),'missing':missing};
  if missing:r['blockers'].append('MANIFEST_COLUMNS_MISSING')
 if 'convnextv2' in a.models and not a.model_config:r['blockers'].append('CONVNEXTV2_CONFIG_REQUIRED')
 if a.model_config and not Path(a.model_config).exists():r['blockers'].append('MODEL_CONFIG_MISSING')
 for m in a.models:
  for s in a.seeds:
   for st in [1,2]:r['jobs'].append({'model':m,'seed':s,'stage':st,'output':str(ROOT/f'outputs_{m}_stage{st}_s{s}_oneclick_v2_1')})
 r['decision']='PASS_TO_RUN' if not r['blockers'] else 'REVIEW_PREREQUISITES';out=ROOT/'TWOSTAGE_MULTISEED_PREREQUISITES_V2.json';out.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if __name__=='__main__':main()
