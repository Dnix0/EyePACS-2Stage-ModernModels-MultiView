from pathlib import Path
import pandas as pd, json, hashlib
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs_retfound_mae_naturecfp_direct_s42_b16w2_v2_retinal_conservative'
PRED=OUT/'best_f1_validation_predictions.csv'
MAN=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
if not PRED.exists(): raise FileNotFoundError(PRED)
if not MAN.exists(): raise FileNotFoundError(MAN)
d=pd.read_csv(PRED); m=pd.read_csv(MAN)
# Use image_path as stable alignment key, normalize Windows separators/case.
def key(s): return s.astype(str).str.replace('\\\\','/',regex=False).str.lower()
d['_key']=key(d['image_path']); m['_key']=key(m['image_path'])
if d['_key'].duplicated().any() or m['_key'].duplicated().any(): raise RuntimeError('duplicate image_path key')
cols=[c for c in ['_key','manifest_row','image_name'] if c in m.columns]
x=d.drop(columns=[c for c in ['manifest_row','image_name'] if c in d.columns]).merge(m[cols],on='_key',how='left',validate='one_to_one')
if x['manifest_row'].isna().any() or x['image_name'].isna().any(): raise RuntimeError('metadata enrichment left missing values')
x=x.drop(columns=['_key'])
# Reorder metadata first
front=[c for c in ['manifest_row','patient_id','eye','dr_grade','image_name','image_path','y_true','probability','prediction'] if c in x]
x=x[front+[c for c in x.columns if c not in front]]
x.to_csv(PRED,index=False,float_format='%.17g')
# Reproduce predictions using exact stored threshold, but preserve official saved prediction and report mismatch.
rc=json.load(open(OUT/'RUN_COMPLETE.json',encoding='utf-8')); t=float(rc['best']['threshold'])
calc=(x.probability.to_numpy(float)>=t).astype(int); mismatch=int((calc!=x.prediction.to_numpy(int)).sum())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
a={'n':len(x),'threshold':t,'manifest_row_missing':int(x.manifest_row.isna().sum()),'image_name_missing':int(x.image_name.isna().sum()),'prediction_mismatch_after_reload':mismatch,'prediction_csv_sha256':sha(PRED),'manifest_sha256':sha(MAN)}
(OUT/'PREDICTION_METADATA_ENRICHMENT_AUDIT.json').write_text(json.dumps(a,indent=2),encoding='utf-8')
print(json.dumps(a,indent=2))
