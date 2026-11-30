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
 candidates=[]
 for base in [Path('D:/APTOS'),Path('D:/aptos'),Path('D:/APTOS_download'),Path('D:/aptos_download'),Path('D:/APTOS2019'),Path('D:/aptos2019')]:
  if base.exists(): candidates.append(base)
 if not candidates:
  candidates=[p for p in Path('D:/').iterdir() if p.is_dir() and 'aptos' in p.name.lower()]
 csvs=[]; images=[]
 for b in candidates:
  csvs += list(b.rglob('*.csv'))
  images += [p for p in b.rglob('*') if p.is_file() and p.suffix.lower() in EXTS]
 valid=[]
 for p in csvs:
  try:
   d=pd.read_csv(p,nrows=5); cols={str(c).strip().lower():c for c in d.columns}
   idc=next((cols[x] for x in ['id_code','image_id','id'] if x in cols),None)
   gc=next((cols[x] for x in ['diagnosis','dr_grade','grade'] if x in cols),None)
   if idc and gc: valid.append((p,idc,gc))
  except Exception: pass
 if not valid: raise FileNotFoundError('No APTOS label CSV with id_code/diagnosis columns found on D drive.')
 # Prefer train labels with 3662 rows.
 scored=[]
 for p,idc,gc in valid:
  d=pd.read_csv(p); scored.append((abs(len(d)-EXPECTED_N),0 if 'train' in p.name.lower() else 1,p,idc,gc,d))
 _,_,label,idc,gc,d=sorted(scored,key=lambda x:(x[0],x[1]))[0]
 by={}
 for p in images: by.setdefault(p.stem.lower(),[]).append(p)
 rows=[]
 for _,r in d.iterrows():
  s=Path(str(r[idc]).strip()).stem.lower(); hits=by.get(s,[]); g=int(r[gc])
  rows.append({'dataset':'APTOS2019','image_id':str(r[idc]).strip(),'image_stem':s,'image_path':str(hits[0]) if len(hits)==1 else '', 'image_match_count':len(hits),'dr_grade':g,'direct_target_geq2':int(g>=2),'stage1_target_geq1':int(g>=1),'stage2_eligible':int(g>=1),'stage2_target_geq2':int(g>=2)})
 m=pd.DataFrame(rows)
 audit={'searched_roots':[str(x) for x in candidates],'label_csv':str(label),'label_sha256':sha(label),'n':len(m),'positive':int(m.direct_target_geq2.sum()),'grade_counts':{str(k):int(v) for k,v in m.dr_grade.value_counts().sort_index().items()},'missing_or_ambiguous_images':int(m.image_match_count.ne(1).sum())}
 audit['decision']='PASS' if len(m)==EXPECTED_N and int(m.direct_target_geq2.sum())==EXPECTED_POS and m.image_match_count.eq(1).all() else 'REVIEW'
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
