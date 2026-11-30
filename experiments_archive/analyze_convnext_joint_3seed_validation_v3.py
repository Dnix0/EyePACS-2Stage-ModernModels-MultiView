from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             brier_score_loss, log_loss)

RELATIVE_FILES = {
    42: Path('outputs_convnext_joint_cumulative_ordinal_s42_b8w2_v2') / 'CONVNEXT_JOINT_S42_B8W2_BESTF1_VALIDATION.csv.csv',
    1234: Path('outputs_convnext_joint_cumulative_ordinal_s1234_b8w2_v3') / 'best_f1_validation_predictions.csv',
    2025: Path('outputs_convnext_joint_cumulative_ordinal_s2025_b8w2_v3') / 'best_f1_validation_predictions.csv',
}
REQUIRED = ['manifest_row','patient_id','eye','dr_grade','image_name','image_path','y_ge1','y_ge2','p_ge1','p_ge2']
SEEDS = (42, 1234, 2025)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def exact_threshold(y, p):
    best_key, best_t = None, None
    for t in np.unique(p):
        pred = (p >= t).astype(np.int64)
        f1 = f1_score(y, pred, zero_division=0)
        recall = recall_score(y, pred, zero_division=0)
        key = (f1, recall, -float(t))
        if best_key is None or key > best_key:
            best_key, best_t = key, float(t)
    return best_t

def metric_dict(y, p, t):
    pred = (p >= t).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        'threshold': float(t), 'n': int(len(y)),
        'accuracy': float(accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'specificity': float(tn / (tn + fp)),
        'f1': float(f1_score(y, pred, zero_division=0)),
        'auroc': float(roc_auc_score(y, p)),
        'brier': float(brier_score_loss(y, p)),
        'nll': float(log_loss(y, clipped, labels=[0, 1])),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView')
    ap.add_argument('--out', default='analysis_convnext_joint_b8w2_3seed_validation_v3')
    args = ap.parse_args()
    project = Path(args.root)
    out = project / args.out
    out.mkdir(parents=True, exist_ok=True)

    frames, audit = {}, []
    for seed in SEEDS:
        path = project / RELATIVE_FILES[seed]
        if not path.is_file():
            raise FileNotFoundError(f'Seed {seed} file not found: {path}')
        df = pd.read_csv(path)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise RuntimeError(f'Seed {seed} missing columns: {missing}; columns={list(df.columns)}')
        if df['manifest_row'].duplicated().any():
            raise RuntimeError(f'Seed {seed}: duplicate manifest_row detected')
        if not np.isfinite(df[['p_ge1','p_ge2']].to_numpy(float)).all():
            raise RuntimeError(f'Seed {seed}: non-finite probability detected')
        frames[seed] = df[REQUIRED].copy()
        audit.append({'seed': seed, 'path': str(path), 'rows': int(len(df)),
                      'sha256': sha256(path), 'columns': list(df.columns)})

    reference = frames[42].sort_values('manifest_row').reset_index(drop=True)
    identity_cols = ['manifest_row','patient_id','eye','dr_grade','image_name','image_path','y_ge1','y_ge2']
    merged = reference[identity_cols].copy()
    merged['p_ge1_s42'] = reference['p_ge1'].to_numpy(float)
    merged['p_ge2_s42'] = reference['p_ge2'].to_numpy(float)

    alignment = []
    for seed in (1234, 2025):
        current = frames[seed].sort_values('manifest_row').reset_index(drop=True)
        checks = {c: bool(reference[c].astype(str).equals(current[c].astype(str))) for c in identity_cols}
        if len(reference) != len(current) or not all(checks.values()):
            raise RuntimeError(f'Seed {seed} alignment failure: rows42={len(reference)}, rows={len(current)}, checks={checks}')
        merged[f'p_ge1_s{seed}'] = current['p_ge1'].to_numpy(float)
        merged[f'p_ge2_s{seed}'] = current['p_ge2'].to_numpy(float)
        alignment.append({'seed': seed, 'rows': int(len(current)), 'column_match': checks})

    merged['p_ge1_mean'] = merged[[f'p_ge1_s{s}' for s in SEEDS]].mean(axis=1)
    merged['p_ge2_mean'] = merged[[f'p_ge2_s{s}' for s in SEEDS]].mean(axis=1)
    if not np.all(merged['p_ge1_mean'].to_numpy() >= merged['p_ge2_mean'].to_numpy()):
        raise RuntimeError('Mean-probability monotonicity violation detected: p_ge1_mean < p_ge2_mean')

    y2 = merged['y_ge2'].to_numpy(np.int64)
    p2 = merged['p_ge2_mean'].to_numpy(float)
    t2 = exact_threshold(y2, p2)
    ge2_metrics = metric_dict(y2, p2, t2)
    merged['y_pred_ge2'] = (p2 >= t2).astype(np.int64)

    y1 = merged['y_ge1'].to_numpy(np.int64)
    p1 = merged['p_ge1_mean'].to_numpy(float)
    t1 = exact_threshold(y1, p1)
    ge1_metrics = metric_dict(y1, p1, t1)
    merged['y_pred_ge1'] = (p1 >= t1).astype(np.int64)

    mean_csv = out / 'CONVNEXT_JOINT_B8W2_3SEED_MEAN_VALIDATION.csv'
    metrics_csv = out / 'CONVNEXT_JOINT_B8W2_3SEED_VALIDATION_METRICS.csv'
    lock_json = out / 'CONVNEXT_JOINT_B8W2_3SEED_THRESHOLD_LOCK.json'
    merged.to_csv(mean_csv, index=False)
    pd.DataFrame([
        {'endpoint': 'grade_ge2', **ge2_metrics},
        {'endpoint': 'grade_ge1', **ge1_metrics}
    ]).to_csv(metrics_csv, index=False)

    lock = {
        'decision': 'LOCKED_VALIDATION_ONLY',
        'system': 'ConvNeXt V2-Base Joint Cumulative Ordinal B8W2',
        'seeds': list(SEEDS),
        'seed42_version_note': 'Seed42 output folder is v2; seeds1234/2025 are v3. Prediction schema and row alignment were audited.',
        'aggregation': 'equal arithmetic raw probability mean',
        'selection_data': 'validation only',
        'protected_test_access': False,
        'threshold_policy': 'exact_unique_F1_then_recall_then_lower_threshold',
        't_final_raw_ge2': t2,
        't_final_raw_ge1': t1,
        'internal_test_threshold_tuning': False,
        'ge2_metrics': ge2_metrics,
        'ge1_metrics': ge1_metrics,
        'input_audit': audit,
        'alignment_audit': alignment,
        'output_sha256': {'mean_validation_csv': sha256(mean_csv), 'metrics_csv': sha256(metrics_csv)}
    }
    lock_json.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(lock, indent=2, ensure_ascii=False))
    print('\nOUTPUT_DIR =', out)

if __name__ == '__main__':
    main()
