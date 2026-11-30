from pathlib import Path
import csv, json, numpy as np
ROOT=Path(__file__).resolve().parent
run=ROOT/'outputs_convnext_direct_s42_recovery_full_v1'
npz_path=run/'best_f1_validation_predictions.npz'
if not npz_path.exists(): raise FileNotFoundError(npz_path)
z=np.load(npz_path,allow_pickle=False)
required=['y_true','y_prob']
missing=[k for k in required if k not in z.files]
if missing: raise KeyError(f'Missing arrays: {missing}; available={z.files}')
y=np.asarray(z['y_true']).reshape(-1);p=np.asarray(z['y_prob']).reshape(-1)
if len(y)!=len(p): raise ValueError(f'Length mismatch: y_true={len(y)}, y_prob={len(p)}')
out=run/'best_f1_validation_predictions_upload.csv'
with out.open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['row_index','y_true','y_prob'])
 for i,(a,b) in enumerate(zip(y,p)):w.writerow([i,int(a),format(float(b),'.17g')])
audit={'source':str(npz_path),'output':str(out),'available_arrays':z.files,'n':len(y),'positive_n':int(y.sum()),'negative_n':int(len(y)-y.sum()),'prob_min':float(p.min()),'prob_max':float(p.max()),'prob_mean':float(p.mean()),'prob_std':float(p.std())}
(run/'best_f1_validation_predictions_upload_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(json.dumps(audit,indent=2));print(out)
