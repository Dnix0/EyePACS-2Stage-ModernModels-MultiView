from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView')
RUN_ROOT = ROOT / 'outputs_legacy3_seed42_bce_v1'
OUT = ROOT / 'exports_d121_cascade_v1'
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    'direct': RUN_ROOT / 'densenet121_direct_S42',
    'stage1': RUN_ROOT / 'densenet121_stage1_S42',
    'stage2': RUN_ROOT / 'densenet121_stage2_S42',
}

required = ['y_true','y_prob','y_pred','patient_id','eye','dr_grade','image_name','image_path','manifest_row']
report = {'decision':'PASS','runs':{},'notes':[]}

for task, run_dir in RUNS.items():
    npz_path = run_dir / 'best_f1_validation_predictions.npz'
    metrics_path = run_dir / 'best_f1_metrics.json'
    if not npz_path.is_file():
        raise FileNotFoundError(npz_path)
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    with np.load(npz_path, allow_pickle=False) as z:
        missing = [k for k in required if k not in z.files]
        if missing:
            raise ValueError(f'{task}: missing keys {missing}; available={z.files}')
        data = {k: np.asarray(z[k]).reshape(-1) for k in required}
        meta = {k: np.asarray(z[k]).tolist() for k in z.files if k.startswith('meta_')}
    lengths = {k:len(v) for k,v in data.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f'{task}: length mismatch {lengths}')
    df = pd.DataFrame(data)
    if df['manifest_row'].duplicated().any():
        raise ValueError(f'{task}: duplicate manifest_row')
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    df.insert(0, 'task', task)
    df['selected_threshold'] = float(metrics['threshold'])
    csv_path = OUT / f'D121_{task.upper()}_S42_BESTF1_VALIDATION.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    metadata = {
        'task':task, 'model':'densenet121', 'seed':42, 'split':'val',
        'rows':len(df), 'selected_threshold':float(metrics['threshold']),
        'source_npz':str(npz_path), 'source_metrics':str(metrics_path),
        'npz_metadata':meta,
    }
    (OUT / f'D121_{task.upper()}_S42_METADATA.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    report['runs'][task] = metadata

# Cross-file alignment audits
direct = pd.read_csv(OUT/'D121_DIRECT_S42_BESTF1_VALIDATION.csv')
stage1 = pd.read_csv(OUT/'D121_STAGE1_S42_BESTF1_VALIDATION.csv')
stage2 = pd.read_csv(OUT/'D121_STAGE2_S42_BESTF1_VALIDATION.csv')
if len(direct) != 7026 or len(stage1) != 7026 or len(stage2) != 1892:
    raise ValueError(f'Unexpected rows: direct={len(direct)}, stage1={len(stage1)}, stage2={len(stage2)}')
keys=['manifest_row','image_name','patient_id','eye','dr_grade']
if not direct[keys].equals(stage1[keys]):
    raise ValueError('Direct and Stage1 alignment mismatch')
merged = direct[keys].merge(stage2[keys], on=keys, how='inner')
if len(merged) != 1892:
    raise ValueError(f'Stage2 alignment mismatch: matched {len(merged)} of 1892')
if (stage2['dr_grade'] == 0).any():
    raise ValueError('Stage2 contains Grade 0')
report['alignment'] = {'direct_stage1_exact':True,'stage2_matched_rows':len(merged),'stage2_grade0_rows':0}
(OUT/'D121_EXPORT_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
(OUT/'README_UPLOAD.txt').write_text(
    'Upload the three BESTF1_VALIDATION CSV files first. If upload slots are limited to 3, metadata and audit JSON can be uploaded in the next turn.\n',
    encoding='utf-8')
print(json.dumps(report,indent=2,ensure_ascii=False))
