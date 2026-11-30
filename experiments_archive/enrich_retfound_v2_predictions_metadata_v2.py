from pathlib import Path
import pandas as pd, numpy as np, json, hashlib, os

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs_retfound_mae_naturecfp_direct_s42_b16w2_v2_retinal_conservative'
PRED=OUT/'best_f1_validation_predictions.csv'
MAN=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
RUN=OUT/'RUN_COMPLETE.json'
AUDIT=OUT/'PREDICTION_METADATA_ENRICHMENT_AUDIT_V2.json'

for p in [PRED,MAN,RUN]:
    if not p.exists(): raise FileNotFoundError(p)

def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def norm_path(s):
    return (s.astype(str).str.replace('\\\\','/',regex=False)
            .str.replace('\\','/',regex=False).str.lower().str.strip())

d=pd.read_csv(PRED)
m=pd.read_csv(MAN)
# Create stable manifest row if the original manifest did not store it explicitly.
if 'manifest_row' not in m.columns:
    m=m.reset_index(names='manifest_row')
if 'image_name' not in m.columns:
    if 'image_path' not in m.columns: raise RuntimeError('manifest lacks both image_name and image_path')
    m['image_name']=m['image_path'].astype(str).map(lambda x: Path(x).name)
if 'image_path' not in d.columns or 'image_path' not in m.columns:
    raise RuntimeError('image_path is required in prediction and manifest files')

d['_key']=norm_path(d['image_path']); m['_key']=norm_path(m['image_path'])
if d['_key'].duplicated().any(): raise RuntimeError('duplicate prediction image_path keys')
if m['_key'].duplicated().any(): raise RuntimeError('duplicate manifest image_path keys')
# Drop stale empty metadata from prediction before merge.
d=d.drop(columns=[c for c in ['manifest_row','image_name'] if c in d.columns])
x=d.merge(m[['_key','manifest_row','image_name']],on='_key',how='left',validate='one_to_one')
if x['manifest_row'].isna().any() or x['image_name'].isna().any():
    bad=x.loc[x['manifest_row'].isna() | x['image_name'].isna(),['image_path']].head(20)
    raise RuntimeError('metadata enrichment left missing values:\n'+bad.to_string(index=False))
x=x.drop(columns=['_key'])
front=[c for c in ['manifest_row','patient_id','eye','dr_grade','image_name','image_path','y_true','probability','prediction'] if c in x]
x=x[front+[c for c in x.columns if c not in front]]
# Save with enough significant digits for probability lineage.
x.to_csv(PRED,index=False,float_format='%.17g')
rc=json.load(open(RUN,encoding='utf-8')); t=float(rc['best']['threshold'])
calc=(x['probability'].to_numpy(float)>=t).astype(int)
saved=x['prediction'].to_numpy(int)
mismatch=int((calc!=saved).sum())
audit={
 'protocol':'RETFOUND_V2_PREDICTION_METADATA_ENRICHMENT_AUDIT_V2',
 'n':len(x),'threshold':t,
 'manifest_row_source':'existing manifest column' if 'manifest_row' in pd.read_csv(MAN,nrows=1).columns else 'zero-based manifest CSV row index',
 'image_name_source':'existing manifest column' if 'image_name' in pd.read_csv(MAN,nrows=1).columns else 'basename of manifest image_path',
 'manifest_row_missing':int(x['manifest_row'].isna().sum()),
 'image_name_missing':int(x['image_name'].isna().sum()),
 'prediction_mismatch_after_reload':mismatch,
 'mismatch_rows':x.loc[calc!=saved,['manifest_row','patient_id','eye','dr_grade','image_name','probability','prediction']].to_dict('records'),
 'prediction_csv_sha256':sha256(PRED),'manifest_sha256':sha256(MAN),
 'internal_access':False,'external_access':False
}
AUDIT.write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(audit,indent=2,ensure_ascii=False))
print('OUTPUT=',AUDIT)
