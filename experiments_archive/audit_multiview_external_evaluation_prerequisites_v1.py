from pathlib import Path
import hashlib, json, re
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_multiview_external_evaluation_preflight_v1'
OUT.mkdir(exist_ok=True)
DATASETS=['messidor','idrid','aptos']
EXTS={'.csv','.json','.py','.bat','.txt','.npz'}

def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

report={'decision':'PREFLIGHT_ONLY_NO_EXTERNAL_INFERENCE','external_labels_used_for_selection':False,'datasets':{},'existing_scripts':[],'required_locked_configuration':{
 'ensemble':'MaxViT SV 0.50 + SwinV2 MV 0.50','primary':'Hard Cascade','secondary':'Soft Product',
 'stage1_threshold':0.4220639541745186,'stage2_threshold':0.4869550143678982,'soft_threshold':0.4382280641240555,
 'maxvit_batch_workers':[8,4],'swinv2_sv_batch_workers':[16,2],'swinv2_mv_batch_workers':[4,4]}}

for ds in DATASETS:
 items=[]
 for p in ROOT.rglob('*'):
  if not p.is_file() or p.suffix.lower() not in EXTS: continue
  s=str(p).lower()
  if ds not in s: continue
  try:
   x={'path':str(p.relative_to(ROOT)),'suffix':p.suffix.lower(),'size':p.stat().st_size}
   if p.stat().st_size<50_000_000:x['sha256']=sha256(p)
   if p.suffix.lower()=='.csv':
    try:
     d=pd.read_csv(p,nrows=5);x['columns']=d.columns.tolist()
     # Count only reasonably sized CSVs.
     if p.stat().st_size<30_000_000:
      full=pd.read_csv(p);x['rows']=len(full)
      for c in ['image','image_id','image_name','image_path','patient_id','patient_id_external','dr_grade','direct_target_geq2','primary_eligible']:
       if c in full.columns:x[f'{c}_nonmissing']=int(full[c].notna().sum())
    except Exception as e:x['csv_error']=repr(e)
   items.append(x)
  except Exception as e:items.append({'path':str(p),'error':repr(e)})
 report['datasets'][ds]={'items':items}

for p in ROOT.glob('*.py'):
 try:
  t=p.read_text(encoding='utf-8',errors='ignore').lower()
  if any(ds in t for ds in DATASETS) and any(k in t for k in ['multiview','multi_view','swinmv','equalmean','stage2']):
   report['existing_scripts'].append({'path':p.name,'sha256':sha256(p),'mentions':[ds for ds in DATASETS if ds in t]})
 except Exception: pass

report['gates']=[
 'Official dataset manifest with image path, grade, direct target, and patient identifier where applicable',
 'Zero duplicate image keys and expected gradable-sample count',
 'SwinV2 MV 5-view cache root on approved drive or a locked deterministic cache builder',
 'Workers=4 smoke test: exact image order, zero duplicates, zero cache misses, and probability comparison with workers=0 reference',
 'MaxViT SV batch=8 workers=4 and SwinV2 MV batch=4 workers=4',
 'Twelve fixed checkpoints and SHA-256 lineage',
 'Equal 0.50:0.50 formula and locked thresholds read from lock JSON',
 'No external-label threshold, weight, checkpoint, or path-priority selection',
 'Checkpoint-level prediction cache/resume enabled before full evaluation'
]
(OUT/'MULTIVIEW_EXTERNAL_EVALUATION_PREFLIGHT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
with open(OUT/'MULTIVIEW_EXTERNAL_EVALUATION_REQUIRED_FILES.txt','w',encoding='utf-8') as f:
 for ds in DATASETS:
  f.write(f'[{ds.upper()}]\n')
  for x in report['datasets'][ds]['items']:f.write(x.get('path',str(x))+'\n')
  f.write('\n')
print(json.dumps({'decision':report['decision'],'output':str(OUT.resolve()),'candidate_counts':{k:len(v['items']) for k,v in report['datasets'].items()},'existing_scripts':report['existing_scripts']},ensure_ascii=False,indent=2))
