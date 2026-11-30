from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if not (ROOT / 'src').is_dir():
    ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT / 'src'))

from eyepacs2stage.manifest import ManifestTable
from eyepacs2stage.dataset import EyePACSTaskDataset
from eyepacs2stage.transforms import build_transforms
from eyepacs2stage.models import build_model
from eyepacs2stage.reproducibility import set_global_seed, seed_worker


def load_model_state(checkpoint_path: Path, model: torch.nn.Module, device: torch.device) -> dict:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'model_state' not in payload:
        raise ValueError(f'Checkpoint has no model_state key: {checkpoint_path}')
    model.load_state_dict(payload['model_state'])
    return payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default=str(ROOT / 'outputs_legacy3_seed42_bce_v1/densenet121_stage2_S42/best_f1.pth'))
    p.add_argument('--manifest', default=str(ROOT / 'data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv'))
    p.add_argument('--path-root', default=None)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threshold', type=float, default=0.33)
    p.add_argument('--output-dir', default=str(ROOT / 'exports_d121_cascade_v2'))
    args = p.parse_args()

    set_global_seed(args.seed)
    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Important: use the DIRECT validation view to retain all 7,026 rows.
    # The trained Stage 2 checkpoint is applied to every validation image.
    table = ManifestTable(args.manifest, 'direct', 'val')
    _, val_transform = build_transforms(384)
    dataset = EyePACSTaskDataset(
        table,
        val_transform,
        path_override_root=args.path_root,
        verify_paths=False,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed + 200000)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=False,
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model('densenet121', pretrained=False).to(device)
    payload = load_model_state(checkpoint, model, device)
    model.eval()

    rows = []
    amp_enabled = torch.cuda.is_available()
    with torch.no_grad():
        for batch in loader:
            images = batch['image_tensor'].to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=amp_enabled):
                logits = model(images).view(-1)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= args.threshold).astype(np.int8)
            n = len(probs)
            for i in range(n):
                rows.append({
                    'task': 'stage2_full_validation_inference',
                    'manifest_row': int(batch['manifest_row'][i]),
                    'image_name': str(batch['image_name'][i]),
                    'image_path': str(batch['image_path'][i]),
                    'patient_id': str(batch['patient_id'][i]),
                    'eye': str(batch['eye'][i]),
                    'dr_grade': int(batch['dr_grade'][i]),
                    'direct_target_geq2': int(batch['target'][i].item()),
                    'stage2_prob': float(probs[i]),
                    'stage2_pred': int(preds[i]),
                    'stage2_threshold': float(args.threshold),
                })

    df = pd.DataFrame(rows)
    if len(df) != 7026:
        raise ValueError(f'Expected 7026 validation rows, found {len(df)}')
    if df['manifest_row'].duplicated().any():
        raise ValueError('Duplicate manifest_row values')
    if not np.isfinite(df['stage2_prob']).all():
        raise ValueError('Non-finite Stage 2 probabilities')

    csv_path = output_dir / 'D121_STAGE2_S42_FULL_VALIDATION_INFERENCE.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    audit = {
        'decision': 'PASS',
        'rows': int(len(df)),
        'grade_counts': {str(k): int(v) for k, v in df['dr_grade'].value_counts().sort_index().items()},
        'grade0_rows': int((df['dr_grade'] == 0).sum()),
        'stage1_filter_used': False,
        'ground_truth_filter_used': False,
        'checkpoint': str(checkpoint),
        'checkpoint_epoch': int(payload.get('epoch', -1)),
        'threshold': float(args.threshold),
        'output_csv': str(csv_path),
        'note': 'Stage 2 was trained on Grade 1-4 but inferred on all validation images for unbiased Real Cascade evaluation.'
    }
    audit_path = output_dir / 'D121_STAGE2_FULL_VALIDATION_INFERENCE_AUDIT.json'
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
