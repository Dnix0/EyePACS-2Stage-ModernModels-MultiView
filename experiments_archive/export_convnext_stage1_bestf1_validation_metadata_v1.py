from __future__ import annotations
import csv, hashlib, json, sys, traceback
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from eyepacs2stage.manifest import ManifestTable
from eyepacs2stage.dataset import EyePACSTaskDataset
from eyepacs2stage.transforms import build_transforms
from eyepacs2stage.models import build_model
from eyepacs2stage.reproducibility import set_global_seed, seed_worker
from torch.utils.data import DataLoader

RUN = ROOT / 'outputs_convnext_stage1_s42_recovery_full_v1'
MANIFEST = ROOT / 'data' / 'manifests' / 'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
CKPT = RUN / 'best_f1.pth'
OUT_CSV = RUN / 'best_f1_stage1_validation_predictions_with_metadata.csv'
OUT_AUDIT = RUN / 'best_f1_stage1_validation_metadata_export_audit.json'
SEED = 42


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def value_from_item(item, keys, default=''):
    for key in keys:
        if key in item:
            value = item[key]
            if torch.is_tensor(value):
                if value.numel() == 1:
                    return value.item()
                return value.detach().cpu().tolist()
            if isinstance(value, np.generic):
                return value.item()
            return value
    return default


def main():
    if not CKPT.exists():
        raise FileNotFoundError(CKPT)
    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    set_global_seed(SEED)
    device = torch.device('cuda')
    _, val_transform = build_transforms(384)
    table = ManifestTable(str(MANIFEST), 'stage1', 'val')
    dataset = EyePACSTaskDataset(table, val_transform, verify_paths=False)
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=seed_worker,
        persistent_workers=False,
        generator=torch.Generator().manual_seed(SEED + 100000),
    )

    model = build_model('convnextv2_base', pretrained=False).to(device)
    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval()

    rows = []
    global_index = 0
    with torch.no_grad():
        for batch in loader:
            images = batch['image_tensor'].to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(images).view(-1)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f'Non-finite logits near validation row {global_index}')
            probs = torch.sigmoid(logits).float().cpu().numpy()
            batch_n = len(probs)
            for j in range(batch_n):
                item = {}
                for key, value in batch.items():
                    try:
                        if torch.is_tensor(value):
                            item[key] = value[j]
                        elif isinstance(value, (list, tuple)):
                            item[key] = value[j]
                    except Exception:
                        pass
                y = int(float(value_from_item(item, ['target', 'label', 'direct_target_geq2'], 0)))
                row = {
                    'validation_order': global_index,
                    'manifest_row': value_from_item(item, ['manifest_row', 'row_index', 'index'], global_index),
                    'patient_id': value_from_item(item, ['patient_id', 'patient', 'patientid']),
                    'eye': value_from_item(item, ['eye', 'laterality', 'side']),
                    'dr_grade': value_from_item(item, ['dr_grade', 'grade', 'level']),
                    'image_name': value_from_item(item, ['image_name', 'filename', 'file_name', 'name']),
                    'image_path': value_from_item(item, ['image_path', 'path', 'filepath']),
                    'stage1_y_true': y,
                    'direct_y_true': int(float(value_from_item(item, ['direct_target_geq2'], int(float(value_from_item(item, ['dr_grade','grade','level'], 0))) >= 2))),
                    'y_prob': format(float(probs[j]), '.17g'),
                }
                rows.append(row)
                global_index += 1

    fields = ['validation_order','manifest_row','patient_id','eye','dr_grade','image_name','image_path','stage1_y_true','direct_y_true','y_prob']
    with OUT_CSV.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)

    y = np.array([int(r['stage1_y_true']) for r in rows])
    p = np.array([float(r['y_prob']) for r in rows])
    metadata_nonempty = {k: sum(str(r[k]) != '' for r in rows) for k in fields[:-2]}
    audit = {
        'decision': 'PASS' if len(rows) == len(dataset) else 'FAIL',
        'checkpoint': str(CKPT),
        'checkpoint_epoch': ckpt.get('epoch'),
        'checkpoint_best': ckpt.get('best'),
        'manifest': str(MANIFEST),
        'manifest_sha256': sha256(MANIFEST),
        'n_dataset': len(dataset),
        'n_exported': len(rows),
        'stage1_positive_n': int(y.sum()),
        'stage1_negative_n': int(len(y) - y.sum()),
        'prob_min': float(p.min()),
        'prob_max': float(p.max()),
        'prob_mean': float(p.mean()),
        'prob_std': float(p.std()),
        'metadata_nonempty_counts': metadata_nonempty,
        'output_csv': str(OUT_CSV),
        'protected_test_access': False,
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(audit, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        RUN.mkdir(exist_ok=True)
        OUT_AUDIT.write_text(json.dumps({'decision':'FAIL_EXCEPTION','error':repr(exc),'traceback':traceback.format_exc()}, indent=2), encoding='utf-8')
        raise
