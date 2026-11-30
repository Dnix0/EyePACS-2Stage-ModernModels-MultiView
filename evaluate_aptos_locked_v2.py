from pathlib import Path
import gc, hashlib, json, time
import numpy as np, pandas as pd
import torch
import evaluate_idrid_locked as core

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'evaluation_external_aptos_20261024'
EXPECTED_N=3662
EXPECTED_POS=1487
EXTS={'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}

def sha(p): return core.sha(p)
def find_sources():
 manifest=Path(r"C:/Users/User/code/Diabetic_Retinopathy_Ensemble_PatientDefB/analysis/fb06_three_dataset_frozen_zero_shot/aptos2019_manifest.csv")
 if not manifest.exists():
  local=ROOT/'aptos2019_manifest.csv'
  if local.exists(): manifest=local
  else: raise FileNotFoundError(f"APTOS manifest not found: {manifest}")
 raw=pd.read_csv(manifest)
 required={'dataset','cohort','sample_key','image_name','original_path','dr_grade','label_geq2','include_primary','cached_path'}
 missing=required-set(raw.columns)
 if missing: raise KeyError(f"Missing APTOS manifest columns: {sorted(missing)}")
 m=raw[raw.include_primary.astype(str).str.lower().isin(['true','1','1.0'])].copy().reset_index(drop=True)
 m['image_path']=m['original_path'].astype(str)
 original_ok=m.image_path.map(lambda x:Path(x).exists())
 cached_ok=m.cached_path.astype(str).map(lambda x:Path(x).exists())
 m.loc[~original_ok & cached_ok,'image_path']=m.loc[~original_ok & cached_ok,'cached_path'].astype(str)
 m['image_match_count']=m.image_path.map(lambda x:int(Path(x).exists()))
 m['image_id']=m.image_name.astype(str).map(lambda x:Path(x).stem)
 m['image_stem']=m.image_id.str.lower()
 m['direct_target_geq2']=pd.to_numeric(m.label_geq2,errors='raise').astype(int)
 g=pd.to_numeric(m.dr_grade,errors='raise').astype(int);m['dr_grade']=g
 m['stage1_target_geq1']=(g>=1).astype(int);m['stage2_eligible']=(g>=1).astype(int);m['stage2_target_geq2']=(g>=2).astype(int)
 audit={'manifest':str(manifest),'manifest_sha256':sha(manifest),'n':len(m),'positive':int(m.direct_target_geq2.sum()),'grade_counts':{str(k):int(v) for k,v in g.value_counts().sort_index().items()},'duplicate_sample_key':int(m.sample_key.duplicated().sum()),'duplicate_image_name':int(m.image_name.duplicated().sum()),'original_paths_found':int(original_ok.sum()),'cached_paths_used':int((~original_ok & cached_ok).sum()),'missing_images':int(m.image_match_count.ne(1).sum())}
 audit['decision']='PASS' if len(m)==EXPECTED_N and int(m.direct_target_geq2.sum())==EXPECTED_POS and not m.sample_key.duplicated().any() and not m.image_name.duplicated().any() and m.image_match_count.eq(1).all() else 'REVIEW'
 m.to_csv(ROOT/'APTOS_LOCKED_EXTERNAL_MANIFEST.csv',index=False,encoding='utf-8-sig')
 (ROOT/'APTOS_MANIFEST_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 if audit['decision']!='PASS': raise RuntimeError('APTOS manifest audit did not PASS. Inference not opened. Check APTOS_MANIFEST_AUDIT.json')
 return m,ROOT/'APTOS_LOCKED_EXTERNAL_MANIFEST.csv',audit

def main():
 if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
 d,manifest,input_audit=find_sources();OUT.mkdir(exist_ok=True)
 audit={'dataset':'APTOS2019','subset':'official_labeled_train_as_external_cohort','n_images':len(d),'positive_images':int(d.direct_target_geq2.sum()),'manifest':str(manifest),'manifest_sha256':sha(manifest),'patient_level':False,'input_audit':input_audit,'models':{}}
 metrics=[];cis=[];grades=[]
 for mk in ['maxvit','swinv2']:
  probs={q:{} for q in ['direct','stage1','stage2']};audit['models'][mk]={'thresholds':core.TH[mk],'checkpoints':{}}
  for q in probs:
   for s in core.SEEDS:
    probs[q][s],cp=core.infer(mk,q,s,d);audit['models'][mk]['checkpoints'][f'{q}_{s}']={'path':str(cp),'sha256':sha(cp)}
  pdm=np.mean([probs['direct'][s] for s in core.SEEDS],0);p1=np.mean([probs['stage1'][s] for s in core.SEEDS],0);p2=np.mean([probs['stage2'][s] for s in core.SEEDS],0);ps=np.mean([probs['stage1'][s]*probs['stage2'][s] for s in core.SEEDS],0);hard=((p1>=core.TH[mk]['stage1'])&(p2>=core.TH[mk]['stage2'])).astype(float)
  pred=d.copy()
  for q in probs:
   for s in core.SEEDS: pred[f'p_{q}_s{s}']=probs[q][s]
  pred['p_direct_mean3']=pdm;pred['p_stage1_mean3']=p1;pred['p_stage2_mean3']=p2;pred['p_soft_mean_products']=ps;pred['pred_hard_mean3']=hard.astype(int);pred.to_csv(OUT/f'{mk.upper()}_APTOS_PREDICTIONS.csv',index=False,float_format='%.17g')
  methods=[('direct_mean3',d.direct_target_geq2,pdm,core.TH[mk]['direct']),('hard_mean3',d.direct_target_geq2,hard,.5),('soft_mean_products',d.direct_target_geq2,ps,core.TH[mk]['soft'])]
  e=d.stage2_eligible.eq(1);methods.append(('stage2_oracle_mean3',d.loc[e,'stage2_target_geq2'],p2[e],core.TH[mk]['stage2']))
  for name,y,p,t in methods:
   r=core.met(y,p,t);r.update(model=mk,method=name,dataset='APTOS2019',unit='image');metrics.append(r)
   if name!='stage2_oracle_mean3':
    ci=core.bootstrap(y,p,t);cis += [dict(model=mk,method=name,metric=k,ci_low=v[0],ci_high=v[1]) for k,v in ci.items()]
  for name,p,t in [('direct_mean3',pdm,core.TH[mk]['direct']),('hard_mean3',hard,.5),('soft_mean_products',ps,core.TH[mk]['soft'])]:
   z=p>=t
   for g in range(5):
    m=d.dr_grade.eq(g);grades.append(dict(model=mk,method=name,grade=g,n=int(m.sum()),positive_rate=float(z[m].mean())))
 pd.DataFrame(metrics).to_csv(OUT/'LOCKED_APTOS_IMAGE_METRICS.csv',index=False);pd.DataFrame(cis).to_csv(OUT/'APTOS_BOOTSTRAP_95CI.csv',index=False);pd.DataFrame(grades).to_csv(OUT/'APTOS_GRADEWISE_RESULTS.csv',index=False);(OUT/'EVALUATION_AUDIT_AND_RESULTS.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');(OUT/'RUN_COMPLETE.json').write_text(json.dumps({'decision':'PASS','dataset':'APTOS2019','completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'output':str(OUT)},indent=2));print(json.dumps({'PASS':True,'output':str(OUT)},indent=2))
if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();main()
