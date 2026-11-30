from pathlib import Path
import json, hashlib, zipfile, traceback
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCES={
 'densenet121_best_f1_3seed_mean_internal_test': Path(r'C:\Users\User\code\Diabetic_Retinopathy_Ensemble_PatientDefB\analysis\locked_original3_internal_test_once\densenet121_best_f1_3seed_mean_internal_test.npz'),
 'densenet121_focal_3seed_mean_internal_test': Path(r'C:\Users\User\code\Diabetic_Retinopathy_Ensemble_PatientDefB\analysis\FB09_densenet_focal_reinference\densenet121_focal_3seed_mean_internal_test.npz'),
}
OUT=ROOT/'exported_internal_npz_for_complementarity_v1'; OUT.mkdir(exist_ok=True)

ALIASES={
 'y_true':['y_true','labels','label','targets','target','y'],
 'probability':['probability','probabilities','prob','probs','y_prob','y_probs','mean_prob','mean_probability','pred_prob','pred_probs'],
 'prediction':['prediction','predictions','pred','preds','y_pred','y_preds'],
 'patient_id':['patient_id','patient_ids','pid','pids'],
 'image_name':['image_name','image_names','filename','filenames','file_name','file_names'],
 'image_path':['image_path','image_paths','path','paths'],
 'manifest_row':['manifest_row','manifest_rows','row_id','row_ids','indices','index'],
 'eye':['eye','eyes','laterality'],
 'dr_grade':['dr_grade','dr_grades','grade','grades'],
 'threshold':['threshold','best_threshold','internal_threshold','val_threshold'],
}

def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()

def find_key(keys, aliases):
 low={str(k).lower():k for k in keys}
 for a in aliases:
  if a.lower() in low:return low[a.lower()]
 return None

def safe_list(a, max_items=12):
 a=np.asarray(a)
 if a.size<=max_items:return a.tolist()
 flat=a.reshape(-1)
 return flat[:max_items].tolist()+['...']

def main():
 master={'protocol':'EXPORT_INTERNAL_NPZ_FOR_COMPLEMENTARITY_V1','sources':{},'decision':'FAIL'}
 exported=[]
 try:
  for name,path in SOURCES.items():
   item={'source_path':str(path),'exists':path.exists()}
   if not path.exists():
    item['error']='source file not found'; master['sources'][name]=item; continue
   item['sha256']=sha256(path)
   # Trusted local research files. Object arrays are supported for string identifiers.
   z=np.load(path,allow_pickle=True)
   keys=list(z.files); item['keys']=keys; item['arrays']={}
   for k in keys:
    a=np.asarray(z[k]); item['arrays'][k]={'shape':list(a.shape),'dtype':str(a.dtype),'sample':safe_list(a)}
   found={canon:find_key(keys,aliases) for canon,aliases in ALIASES.items()}
   item['resolved_keys']=found
   yk=found['y_true']; pk=found['probability']
   if yk is None or pk is None:
    item['error']='Could not resolve both y_true and probability keys; inspect summary JSON.'
    master['sources'][name]=item; continue
   y=np.asarray(z[yk]).reshape(-1); p=np.asarray(z[pk])
   # Handle per-seed probabilities: average across seed axis when one dimension equals N.
   if p.ndim==1: prob=p.reshape(-1)
   elif p.ndim==2:
    if p.shape[0]==len(y): prob=p.mean(axis=1); item['probability_reduction']='mean axis=1'
    elif p.shape[1]==len(y): prob=p.mean(axis=0); item['probability_reduction']='mean axis=0'
    else: raise RuntimeError(f'{name}: probability shape {p.shape} incompatible with y length {len(y)}')
   else: raise RuntimeError(f'{name}: unsupported probability ndim={p.ndim}')
   if len(prob)!=len(y): raise RuntimeError(f'{name}: y/prob length mismatch')
   df=pd.DataFrame({'y_true':y.astype(int),'probability':prob.astype(float)})
   for canon in ['manifest_row','patient_id','eye','dr_grade','image_name','image_path']:
    k=found[canon]
    if k is not None:
     a=np.asarray(z[k]).reshape(-1)
     if len(a)==len(df):df.insert(len(df.columns)-2,canon,a)
     else:item.setdefault('warnings',[]).append(f'{canon} length {len(a)} != {len(df)}; not exported')
   predk=found['prediction']
   if predk is not None:
    a=np.asarray(z[predk]).reshape(-1)
    if len(a)==len(df):df['prediction']=a.astype(int)
   if 'prediction' not in df:
    tk=found['threshold']; threshold=None
    if tk is not None:
     raw=np.asarray(z[tk]).reshape(-1)
     if len(raw)==1:threshold=float(raw[0])
    if threshold is not None:
     df['prediction']=(df.probability>=threshold).astype(int); item['threshold_used_for_prediction']=threshold
   csv_path=OUT/f'{name}.csv'; df.to_csv(csv_path,index=False,float_format='%.17g'); exported.append(csv_path)
   item.update(exported_csv=str(csv_path),exported_csv_sha256=sha256(csv_path),n=len(df),columns=list(df.columns))
   master['sources'][name]=item
  summary=OUT/'NPZ_EXPORT_SUMMARY.json'; summary.write_text(json.dumps(master,indent=2,ensure_ascii=False),encoding='utf-8'); exported.append(summary)
  txt=OUT/'UPLOAD_INSTRUCTIONS.txt'; txt.write_text('Upload the two exported CSV files and NPZ_EXPORT_SUMMARY.json to Copilot. The original NPZ files are not required.\n',encoding='utf-8'); exported.append(txt)
  zip_path=OUT/'DENSENET_INTERNAL_NPZ_EXPORT_FOR_UPLOAD.zip'
  with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as f:
   for p in exported:f.write(p,p.name)
  master['decision']='PASS' if all(v.get('exported_csv') for v in master['sources'].values()) else 'PARTIAL_REVIEW_SUMMARY'
  summary.write_text(json.dumps(master,indent=2,ensure_ascii=False),encoding='utf-8')
  # refresh ZIP summary after final decision
  with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as f:
   for p in exported:f.write(p,p.name)
  print(json.dumps(master,indent=2,ensure_ascii=False)); print('OUTPUT=',OUT); print('ZIP=',zip_path)
 except Exception as e:
  master['fatal_error']=repr(e);master['traceback']=traceback.format_exc()
  (OUT/'NPZ_EXPORT_SUMMARY.json').write_text(json.dumps(master,indent=2,ensure_ascii=False),encoding='utf-8')
  print(json.dumps(master,indent=2,ensure_ascii=False)); raise
if __name__=='__main__':main()
