from __future__ import annotations
import json, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from eyepacs2stage.manifest import ManifestTable
from eyepacs2stage.dataset import EyePACSTaskDataset
from eyepacs2stage.transforms import build_transforms
from eyepacs2stage.models import build_model
from eyepacs2stage.reproducibility import seed_worker

MANIFEST = ROOT / 'data' / 'manifests' / 'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
SEEDS = (42, 1234, 2025)
BATCH = 4
WORKERS = 4

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def out_dir(seed: int) -> Path:
    return ROOT / f'outputs_convnext_stage2_s{seed}_recovery_full_v1'

def stage1_dir(seed: int) -> Path:
    return ROOT / f'outputs_convnext_stage1_s{seed}_recovery_full_v1'

def load_npz(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z['y_true']).astype(np.int64), np.asarray(z['y_prob']).astype(np.float64)

def main():
    if not MANIFEST.exists():
        raise FileNotFoundError(f'Manifest missing: {MANIFEST}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this evaluation-only export.')

    _, val_transform = build_transforms(384)
    # Use the full Validation population and Grade >=2 target.
    full_table = ManifestTable(str(MANIFEST), 'direct', 'val')
    full_ds = EyePACSTaskDataset(full_table, val_transform, verify_paths=False)
    loader = DataLoader(
        full_ds, batch_size=BATCH, shuffle=False, num_workers=WORKERS,
        pin_memory=True, persistent_workers=False, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(900042)
    )
    device = torch.device('cuda')
    all_results = []

    for seed in SEEDS:
        od = out_dir(seed)
        checkpoint = od / 'best_f1.pth'
        stage2_npz = od / 'best_f1_validation_predictions.npz'
        stage1_npz = stage1_dir(seed) / 'best_f1_validation_predictions.npz'
        if not checkpoint.exists():
            raise FileNotFoundError(f'Checkpoint missing: {checkpoint}')

        ck = torch.load(checkpoint, map_location=device, weights_only=False)
        model = build_model('convnextv2_base', pretrained=False).to(device)
        model.load_state_dict(ck['model'], strict=True)
        model.eval()

        ys, ps = [], []
        with torch.inference_mode():
            for batch in loader:
                x = batch['image_tensor'].to(device, non_blocking=True)
                y = batch['target'].view(-1).cpu().numpy().astype(np.int64)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x).view(-1)
                prob = torch.sigmoid(logits).float().cpu().numpy().astype(np.float64)
                if not np.isfinite(prob).all():
                    raise FloatingPointError(f'Non-finite probability, seed={seed}')
                ys.append(y); ps.append(prob)
        y_full = np.concatenate(ys); p_full = np.concatenate(ps)
        if len(y_full) != 7026:
            raise RuntimeError(f'Expected 7026 full Validation rows, got {len(y_full)}, seed={seed}')

        # Strong lineage audit: the Grade1+ subset from this full inference must
        # reproduce the previously saved Stage2 eligible-subset predictions.
        y_stage1, _ = load_npz(stage1_npz)
        y_stage2_saved, p_stage2_saved = load_npz(stage2_npz)
        if len(y_stage1) != len(y_full):
            raise RuntimeError(f'Stage1/full length mismatch, seed={seed}')
        eligible = y_stage1 == 1
        if int(eligible.sum()) != 1892:
            raise RuntimeError(f'Expected 1892 eligible rows, got {eligible.sum()}, seed={seed}')
        if not np.array_equal(y_full[eligible], y_stage2_saved):
            raise RuntimeError(f'Stage2 label order mismatch, seed={seed}')
        max_abs_diff = float(np.max(np.abs(p_full[eligible] - p_stage2_saved)))
        if max_abs_diff > 1e-7:
            raise RuntimeError(f'Stage2 probability replay mismatch seed={seed}, max_abs_diff={max_abs_diff}')

        csv_path = ROOT / f'CONVNEXT_STAGE2_S{seed}_FULL_VALIDATION.csv'
        pd.DataFrame({
            'validation_order': np.arange(len(y_full), dtype=np.int64),
            'direct_target_geq2': y_full,
            'stage2_probability': p_full,
            'stage2_eligible': eligible.astype(np.int64),
        }).to_csv(csv_path, index=False, encoding='utf-8-sig')

        audit = {
            'protocol': 'CONVNEXT_STAGE2_FULL_VALIDATION_REPLAY_V1',
            'seed': seed,
            'checkpoint': str(checkpoint),
            'checkpoint_epoch': int(ck.get('epoch', -1)),
            'manifest': str(MANIFEST),
            'manifest_sha256': sha256(MANIFEST),
            'full_validation_n': int(len(y_full)),
            'referable_positive_n': int(y_full.sum()),
            'stage2_eligible_n': int(eligible.sum()),
            'eligible_probability_replay_max_abs_diff': max_abs_diff,
            'output_csv': str(csv_path),
            'decision': 'PASS_REPLAY_EXACT',
            'protected_test_access': False,
        }
        audit_path = ROOT / f'CONVNEXT_STAGE2_S{seed}_FULL_VALIDATION_AUDIT.json'
        audit_path.write_text(json.dumps(audit, indent=2), encoding='utf-8')
        all_results.append(audit)
        print(f'[PASS] seed={seed} rows={len(y_full)} eligible={eligible.sum()} replay_diff={max_abs_diff:.3g}')
        del model, ck
        torch.cuda.empty_cache()

    summary = {
        'protocol': 'CONVNEXT_STAGE2_FULL_VALIDATION_3SEED_EXPORT_V1',
        'decision': 'PASS',
        'results': all_results,
        'protected_test_access': False,
    }
    (ROOT / 'CONVNEXT_STAGE2_FULL_VALIDATION_3SEED_EXPORT_SUMMARY.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8'
    )
    print('ALL STAGE2 FULL-VALIDATION EXPORTS COMPLETE')

if __name__ == '__main__':
    main()
