from pathlib import Path
import hashlib, py_compile
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'export_convnext_bestf1_validation_metadata_v1.py'
if not SRC.exists(): raise FileNotFoundError(f'Missing source exporter: {SRC}')
s=SRC.read_text(encoding='utf-8')
required=['outputs_convnext_direct_s42_recovery_full_v1',"'direct'",'best_f1.pth','best_f1_validation_predictions_with_metadata.csv']
missing=[x for x in required if x not in s]
if missing: raise RuntimeError(f'Source exporter lineage mismatch: {missing}')
s=s.replace('outputs_convnext_direct_s42_recovery_full_v1','outputs_convnext_stage1_s42_recovery_full_v1')
s=s.replace("'direct'", "'stage1'")
s=s.replace('best_f1_validation_predictions_with_metadata.csv','best_f1_stage1_validation_predictions_with_metadata.csv')
s=s.replace('best_f1_validation_metadata_export_audit.json','best_f1_stage1_validation_metadata_export_audit.json')
# Add direct endpoint target for downstream cascade audit when possible.
s=s.replace("'y_true': y,", "'stage1_y_true': y,\n                    'direct_y_true': int(float(value_from_item(item, ['direct_target_geq2'], int(float(value_from_item(item, ['dr_grade','grade','level'], 0))) >= 2))),")
s=s.replace("'y_true','y_prob'", "'stage1_y_true','direct_y_true','y_prob'")
s=s.replace("int(r['y_true'])", "int(r['stage1_y_true'])")
s=s.replace("'positive_n': int(y.sum()),", "'stage1_positive_n': int(y.sum()),")
s=s.replace("'negative_n': int(len(y) - y.sum()),", "'stage1_negative_n': int(len(y) - y.sum()),")
out=ROOT/'export_convnext_stage1_bestf1_validation_metadata_v1.py'
out.write_text(s,encoding='utf-8'); py_compile.compile(str(out),doraise=True)
print(out)
print(hashlib.sha256(out.read_bytes()).hexdigest())
