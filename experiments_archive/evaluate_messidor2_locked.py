from pathlib import Path
import gc, hashlib, json, time
import numpy as np, pandas as pd
import torch
import evaluate_idrid_locked as core

ROOT=Path(__file__).resolve().parent
CANDIDATES=[ROOT/'MESSIDOR2_EXTERNAL_MANIFEST_STEM_ALIGNED.csv',ROOT/'MESSIDOR2_EXTERNAL_MANIFEST_AUDIT.csv']
OUT=ROOT/'evaluation_external_messidor2_20261024'

def sha(p): return core.sha(p)
def choose_manifest():
 for p in CANDIDATES:
  if p.exists(): return p
 raise FileNotFoundError('Missing Messidor-2 manifest. Expected MESSIDOR2_EXTERNAL_MANIFEST_STEM_ALIGNED.csv')
def patient_metrics(d,p,t):
 q=pd.DataFrame({'pid':d.patient_id_external.astype(str),'y':d.direct_target_geq2.astype(int),'p':p}).groupby('pid',as_index=False).agg(y=('y','max'),p=('p','max'))
 r=core.met(q.y,q.p,t);r['patients']=len(q);return r,q
def patient_bootstrap(q,t,B=5000,seed=20261024):
 return core.bootstrap(q.y.to_numpy(),q.p.to_numpy(),t,B,seed)
def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 manifest=choose_manifest();raw=pd.read_csv(manifest)
if 'dr_grade' not in raw.columns and 'adjudicated_dr_grade' in raw.columns:
 raw = raw.rename(columns={'adjudicated_dr_grade': 'dr_grade'})
 required={'image_path','patient_id_external','eye','dr_grade','direct_target_geq2','stage1_target_geq1','stage2_eligible','stage2_target_geq2'}
 missing=required-set(raw.columns)
 if missing:raise KeyError(f'Missing manifest columns: {sorted(missing)}')
 d=raw.copy()
 if 'primary_eligible' in d:d=d[d.primary_eligible.astype(str).str.lower().isin(['true','1','1.0'])].copy()
 d=d.dropna(subset=['image_path','dr_grade','direct_target_geq2']).reset_index(drop=True)
 bad=~d.image_path.astype(str).map(lambda x:Path(x).exists())
 if bad.any():d.loc[bad].to_csv(ROOT/'MESSIDOR2_MISSING_IMAGES.csv',index=False);raise FileNotFoundError(f'{int(bad.sum())} images missing')
 if len(d)!=1744 or d.patient_id_external.nunique()!=874 or int(d.direct_target_geq2.sum())!=457:raise RuntimeError(f'Messidor-2 locked count mismatch: n={len(d)}, patients={d.patient_id_external.nunique()}, pos={int(d.direct_target_geq2.sum())}')
 OUT.mkdir(exist_ok=True);audit={'dataset':'Messidor-2','subset':'primary_eligible','n_images':len(d),'n_patients':int(d.patient_id_external.nunique()),'positive_images':int(d.direct_target_geq2.sum()),'manifest':str(manifest),'manifest_sha256':sha(manifest),'aggregation':'bilateral patient max','models':{}};metrics=[];cis=[];grades=[];patient_rows=[];patient_cis=[]
 for mk in ['maxvit','swinv2']:
  probs={q:{} for q in ['direct','stage1','stage2']};audit['models'][mk]={'thresholds':core.TH[mk],'checkpoints':{}}
  for q in probs:
   for s in core.SEEDS:
    probs[q][s],cp=core.infer(mk,q,s,d);audit['models'][mk]['checkpoints'][f'{q}_{s}']={'path':str(cp),'sha256':sha(cp)}
  pdm=np.mean([probs['direct'][s] for s in core.SEEDS],0);p1=np.mean([probs['stage1'][s] for s in core.SEEDS],0);p2=np.mean([probs['stage2'][s] for s in core.SEEDS],0);ps=np.mean([probs['stage1'][s]*probs['stage2'][s] for s in core.SEEDS],0);hard=((p1>=core.TH[mk]['stage1'])&(p2>=core.TH[mk]['stage2'])).astype(float)
  pred=d.copy()
  for q in probs:
   for s in core.SEEDS:pred[f'p_{q}_s{s}']=probs[q][s]
  pred['p_direct_mean3']=pdm;pred['p_stage1_mean3']=p1;pred['p_stage2_mean3']=p2;pred['p_soft_mean_products']=ps;pred['pred_hard_mean3']=hard.astype(int);pred.to_csv(OUT/f'{mk.upper()}_MESSIDOR2_PREDICTIONS.csv',index=False,float_format='%.17g')
  methods=[('direct_mean3',d.direct_target_geq2,pdm,core.TH[mk]['direct']),('hard_mean3',d.direct_target_geq2,hard,.5),('soft_mean_products',d.direct_target_geq2,ps,core.TH[mk]['soft'])]
  e=d.stage2_eligible.eq(1);methods.append(('stage2_oracle_mean3',d.loc[e,'stage2_target_geq2'],p2[e],core.TH[mk]['stage2']))
  for name,y,p,t in methods:
   r=core.met(y,p,t);r.update(model=mk,method=name,dataset='Messidor-2',unit='image');metrics.append(r)
   if name!='stage2_oracle_mean3':
    ci=core.bootstrap(y,p,t);cis += [dict(model=mk,method=name,unit='image',metric=k,ci_low=v[0],ci_high=v[1]) for k,v in ci.items()]
  for name,p,t in [('direct_mean3',pdm,core.TH[mk]['direct']),('soft_mean_products',ps,core.TH[mk]['soft'])]:
   r,q=patient_metrics(d,p,t);r.update(model=mk,method=name,dataset='Messidor-2',unit='patient_max');patient_rows.append(r)
   ci=patient_bootstrap(q,t);patient_cis += [dict(model=mk,method=name,unit='patient_max',metric=k,ci_low=v[0],ci_high=v[1]) for k,v in ci.items()]
  for name,p,t in [('direct_mean3',pdm,core.TH[mk]['direct']),('hard_mean3',hard,.5),('soft_mean_products',ps,core.TH[mk]['soft'])]:
   z=p>=t
   for g in range(5):
    m=d.dr_grade.eq(g);grades.append(dict(model=mk,method=name,grade=g,n=int(m.sum()),positive_rate=float(z[m].mean())))
 pd.DataFrame(metrics).to_csv(OUT/'LOCKED_MESSIDOR2_IMAGE_METRICS.csv',index=False);pd.DataFrame(patient_rows).to_csv(OUT/'LOCKED_MESSIDOR2_PATIENT_MAX_METRICS.csv',index=False);pd.DataFrame(cis+patient_cis).to_csv(OUT/'MESSIDOR2_BOOTSTRAP_95CI.csv',index=False);pd.DataFrame(grades).to_csv(OUT/'MESSIDOR2_GRADEWISE_RESULTS.csv',index=False);(OUT/'EVALUATION_AUDIT_AND_RESULTS.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');(OUT/'RUN_COMPLETE.json').write_text(json.dumps({'decision':'PASS','dataset':'Messidor-2','completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'output':str(OUT)},indent=2));print(json.dumps({'PASS':True,'output':str(OUT)},indent=2))
if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();main()
