from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView')
RUN_ROOT = ROOT / 'outputs_legacy3_seed42_bce_v1'
OUT = ROOT / 'exports_remaining_legacy_predictions_v1'
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    'RESNET50_DIRECT': RUN_ROOT / 'resnet50_direct_S42',
    'RESNET50_STAGE1': RUN_ROOT / 'resnet50_stage1_S42',
    'EFFB3_DIRECT': RUN_ROOT / 'efficientnet_b3_direct_S42',
    'EFFB3_STAGE1': RUN_ROOT / 'efficientnet_b3_stage1_S42',
}
required = ['y_true','y_prob','y_pred','patient_id','eye','dr_grade','image_name','image_path','manifest_row']
audit = {'decision':'PASS','files':{},'alignment':{}}
frames = {}
for name, run_dir in RUNS.items():
    npz_path = run_dir / 'best_f1_validation_predictions.npz'
    metrics_path = run_dir / 'best_f1_metrics.json'
    if not npz_path.is_file(): raise FileNotFoundError(npz_path)
    if not metrics_path.is_file(): raise FileNotFoundError(metrics_path)
    with np.load(npz_path, allow_pickle=False) as z:
        missing=[k for k in required if k not in z.files]
        if missing: raise ValueError(f'{name}: missing keys {missing}; available={z.files}')
        data={k:np.asarray(z[k]).reshape(-1) for k in required}
    if len(set(map(len,data.values()))) != 1: raise ValueError(f'{name}: length mismatch')
    df=pd.DataFrame(data)
    if len(df)!=7026: raise ValueError(f'{name}: expected 7026 rows, found {len(df)}')
    if df.manifest_row.duplicated().any(): raise ValueError(f'{name}: duplicate manifest_row')
    metrics=json.loads(metrics_path.read_text(encoding='utf-8'))
    df.insert(0,'source',name)
    df['selected_threshold']=float(metrics['threshold'])
    path=OUT/f'{name}_S42_BESTF1_VALIDATION.csv'
    df.to_csv(path,index=False,encoding='utf-8-sig')
    frames[name]=df
    audit['files'][name]={'rows':len(df),'threshold':float(metrics['threshold']),'csv':str(path)}

keys=['manifest_row','image_name','patient_id','eye','dr_grade']
base=frames['RESNET50_DIRECT'][keys].astype(str).reset_index(drop=True)
for name,df in frames.items():
    exact=base.equals(df[keys].astype(str).reset_index(drop=True))
    audit['alignment'][name]=exact
    if not exact: raise ValueError(f'{name}: alignment mismatch')

(OUT/'REMAINING_LEGACY_PREDICTION_EXPORT_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(json.dumps(audit,indent=2))
