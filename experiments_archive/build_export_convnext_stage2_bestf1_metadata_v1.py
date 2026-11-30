from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
candidates = [
    ROOT / 'export_convnext_stage1_bestf1_metadata_v1.py',
    ROOT / 'export_convnext_bestf1_validation_metadata_v1.py',
]
src_path = next((p for p in candidates if p.exists()), None)
if src_path is None:
    raise FileNotFoundError(
        'Required template not found. Put export_convnext_stage1_bestf1_metadata_v1.py '
        'or export_convnext_bestf1_validation_metadata_v1.py in the project root.'
    )
text = src_path.read_text(encoding='utf-8')
repls = [
    ('outputs_convnext_stage1_s42_recovery_full_v1', 'outputs_convnext_stage2_s42_recovery_full_v1'),
    ('outputs_convnext_direct_s42_recovery_full_v1', 'outputs_convnext_stage2_s42_recovery_full_v1'),
    ('best_f1_stage1_validation_predictions_with_metadata.csv', 'best_f1_stage2_validation_predictions_with_metadata.csv'),
    ('best_f1_stage1_validation_metadata_export_audit.json', 'best_f1_stage2_validation_metadata_export_audit.json'),
    ('best_f1_validation_predictions_with_metadata.csv', 'best_f1_stage2_validation_predictions_with_metadata.csv'),
    ('best_f1_validation_metadata_export_audit.json', 'best_f1_stage2_validation_metadata_export_audit.json'),
    ("task='stage1'", "task='stage2'"),
    ('task="stage1"', 'task="stage2"'),
    ("'stage1'", "'stage2'"),
    ('"stage1"', '"stage2"'),
    ('stage1_y_true', 'stage2_y_true'),
    ('STAGE1', 'STAGE2'),
    ('Stage 1', 'Stage 2'),
    ('stage1', 'stage2'),
]
for a,b in repls:
    text = text.replace(a,b)
# Keep direct endpoint metadata column if template has it, but ensure expected Stage2 count is not hard-coded.
text = re.sub(r"(['\"]n_dataset['\"]\s*:\s*)7026", r"\1len(dataset)", text)
out = ROOT / 'export_convnext_stage2_bestf1_metadata_v1.py'
out.write_text(text, encoding='utf-8')
compile(text, str(out), 'exec')
print(f'BUILD PASS: {out}')
print(f'TEMPLATE: {src_path}')
