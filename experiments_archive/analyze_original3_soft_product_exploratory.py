from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss


def find_one(root: Path, name: str) -> Path:
    hits = list(root.rglob(name))
    if len(hits) != 1:
        raise FileNotFoundError(f'Expected exactly one {name}; found {len(hits)}: {hits[:20]}')
    return hits[0]


def probability_column(df: pd.DataFrame, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f'No probability column among {candidates}; columns={list(df.columns)}')


def select_f1_threshold(y, prob):
    best = None
    for threshold in np.arange(0.01, 1.00, 0.01):
        pred = (prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        f1 = 2 * tp / (2 * tp + fp + fn)
        key = (f1, -abs(threshold - 0.50), -threshold)
        if best is None or key > best[0]:
            best = (key, float(round(threshold, 2)))
    return best[1]


def metrics(y, pred, prob=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        'accuracy': float((tn + tp) / len(y)),
        'precision': float(tp / (tp + fp)),
        'recall': float(tp / (tp + fn)),
        'specificity': float(tn / (tn + fp)),
        'f1': float(2 * tp / (2 * tp + fp + fn)),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }
    if prob is not None:
        out.update({
            'auroc': float(roc_auc_score(y, prob)),
            'pr_auc': float(average_precision_score(y, prob)),
            'brier': float(brier_score_loss(y, prob)),
        })
    return out


def bootstrap(df, direct_col, soft_col, n_boot=5000, seed=42):
    codes, _ = pd.factorize(df['patient_id'].astype(str))
    n_patients = int(codes.max() + 1)
    y = df['y'].to_numpy()
    counts = np.zeros((2, n_patients, 4), dtype=int)
    for model_index, col in enumerate([direct_col, soft_col]):
        pred = df[col].to_numpy()
        masks = [(y == 0) & (pred == 0), (y == 0) & (pred == 1),
                 (y == 1) & (pred == 0), (y == 1) & (pred == 1)]
        for j, mask in enumerate(masks):
            counts[model_index, :, j] = np.bincount(codes, weights=mask.astype(int), minlength=n_patients)
    def vector(z):
        tn, fp, fn, tp = z
        return np.array([(tn + tp) / z.sum(), tp / (tp + fp), tp / (tp + fn),
                         tn / (tn + fp), 2 * tp / (2 * tp + fp + fn)])
    rng = np.random.default_rng(seed)
    values = np.empty((n_boot, 5))
    for i in range(n_boot):
        sample = rng.integers(0, n_patients, n_patients)
        values[i] = vector(counts[1, sample].sum(0)) - vector(counts[0, sample].sum(0))
    names = ['accuracy', 'precision', 'recall', 'specificity', 'f1']
    return {name: {'lo': float(np.quantile(values[:, i], 0.025)),
                   'hi': float(np.quantile(values[:, i], 0.975))}
            for i, name in enumerate(names)}


def load_probability(root, filename, output_name, candidates):
    path = find_one(root, filename)
    df = pd.read_csv(path)
    col = probability_column(df, candidates)
    keys = ['manifest_row', 'image_name', 'patient_id', 'eye', 'dr_grade']
    return df[keys + [col]].rename(columns={col: output_name}), str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=r'C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView')
    parser.add_argument('--output-dir', default='outputs_original3_soft_product_exploratory_v1')
    args = parser.parse_args()
    root = Path(args.root)
    out = root / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    specs = {
        'd_direct': ('D121_DIRECT_S42_BESTF1_VALIDATION.csv', ['y_prob', 'direct_prob']),
        'r_direct': ('RESNET50_DIRECT_S42_BESTF1_VALIDATION.csv', ['y_prob', 'direct_prob']),
        'e_direct': ('EFFB3_DIRECT_S42_BESTF1_VALIDATION.csv', ['y_prob', 'direct_prob']),
        'd_s1': ('D121_STAGE1_S42_BESTF1_VALIDATION.csv', ['y_prob', 'stage1_prob']),
        'r_s1': ('RESNET50_STAGE1_S42_BESTF1_VALIDATION.csv', ['y_prob', 'stage1_prob']),
        'e_s1': ('EFFB3_STAGE1_S42_BESTF1_VALIDATION.csv', ['y_prob', 'stage1_prob']),
        'd_s2': ('D121_STAGE2_S42_FULL_VALIDATION_INFERENCE.csv', ['stage2_prob', 'y_prob']),
        'r_s2': ('RESNET50_STAGE2_S42_FULL_VALIDATION_INFERENCE.csv', ['stage2_prob', 'y_prob']),
        'e_s2': ('EFFB3_STAGE2_S42_FULL_VALIDATION_INFERENCE.csv', ['stage2_prob', 'y_prob']),
    }
    loaded = {}
    sources = {}
    for name, (filename, candidates) in specs.items():
        loaded[name], sources[name] = load_probability(root, filename, name + '_prob', candidates)

    keys = ['manifest_row', 'image_name', 'patient_id', 'eye', 'dr_grade']
    merged = loaded['d_direct']
    for name in ['r_direct', 'e_direct', 'd_s1', 'r_s1', 'e_s1', 'd_s2', 'r_s2', 'e_s2']:
        merged = merged.merge(loaded[name], on=keys, validate='one_to_one')
    if len(merged) != 7026 or merged['manifest_row'].duplicated().any():
        raise RuntimeError('Alignment audit failed')

    merged['direct_prob'] = merged[['d_direct_prob', 'r_direct_prob', 'e_direct_prob']].mean(axis=1)
    merged['stage1_prob'] = merged[['d_s1_prob', 'r_s1_prob', 'e_s1_prob']].mean(axis=1)
    merged['stage2_prob'] = merged[['d_s2_prob', 'r_s2_prob', 'e_s2_prob']].mean(axis=1)
    merged['soft_product_prob'] = merged['stage1_prob'] * merged['stage2_prob']
    merged['y'] = (merged['dr_grade'] >= 2).astype(int)

    direct_threshold = select_f1_threshold(merged['y'], merged['direct_prob'])
    soft_threshold = select_f1_threshold(merged['y'], merged['soft_product_prob'])
    merged['direct_pred'] = (merged['direct_prob'] >= direct_threshold).astype(int)
    merged['soft_product_pred'] = (merged['soft_product_prob'] >= soft_threshold).astype(int)

    direct = metrics(merged['y'], merged['direct_pred'], merged['direct_prob'])
    soft = metrics(merged['y'], merged['soft_product_pred'], merged['soft_product_prob'])
    metric_names = ['accuracy', 'precision', 'recall', 'specificity', 'f1']
    ci = bootstrap(merged, 'direct_pred', 'soft_product_pred')
    b = int(((merged['direct_pred'] == merged['y']) & (merged['soft_product_pred'] != merged['y'])).sum())
    c = int(((merged['direct_pred'] != merged['y']) & (merged['soft_product_pred'] == merged['y'])).sum())

    patient = merged.groupby(merged['patient_id'].astype(str)).agg(
        y=('y', 'max'), direct=('direct_pred', 'max'), soft=('soft_product_pred', 'max'), positive_eyes=('y', 'sum'))
    unilateral = patient[(patient['y'] == 1) & (patient['positive_eyes'] == 1)]
    grade_detail = []
    for grade, part in merged.groupby('dr_grade'):
        grade_detail.append({
            'grade': int(grade), 'n': int(len(part)),
            'direct_positive_rate': float(part['direct_pred'].mean()),
            'soft_product_positive_rate': float(part['soft_product_pred'].mean()),
        })

    delta = {name: float(soft[name] - direct[name]) for name in metric_names}
    f1_noninferior = ci['f1']['lo'] >= -0.005
    safety_gain = delta['recall'] > 0
    decision = 'SOFT_PRODUCT_CONDITIONAL_GO' if f1_noninferior and safety_gain else 'SOFT_PRODUCT_NO_GO'

    result = {
        'analysis_status': 'EXPLORATORY_SUPPLEMENTARY_ONLY',
        'decision': decision,
        'formula': 'p_final = mean(Stage1 probabilities) * mean(Stage2 probabilities)',
        'thresholds': {'direct': direct_threshold, 'soft_product': soft_threshold},
        'direct': direct,
        'soft_product': soft,
        'delta_soft_minus_direct': delta,
        'patient_clustered_bootstrap_5000_95ci': ci,
        'mcnemar_exact': {
            'direct_correct_soft_wrong': b,
            'direct_wrong_soft_correct': c,
            'p_value': float(binomtest(min(b, c), b + c, 0.5).pvalue),
        },
        'patient_level': {
            'direct': metrics(patient['y'], patient['direct']),
            'soft_product': metrics(patient['y'], patient['soft']),
            'unilateral_positive_n': int(len(unilateral)),
            'direct_unilateral_recall': float(unilateral['direct'].mean()),
            'soft_product_unilateral_recall': float(unilateral['soft'].mean()),
        },
        'grade_detail': grade_detail,
        'predefined_gate': {
            'f1_noninferiority_margin': -0.005,
            'f1_ci_lower_pass': bool(f1_noninferior),
            'recall_direction_pass': bool(safety_gain),
        },
        'source_files': sources,
    }
    (out / 'ORIGINAL3_S42_SOFT_PRODUCT_EXPLORATORY_ANALYSIS.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    merged.to_csv(out / 'ORIGINAL3_S42_SOFT_PRODUCT_ALIGNED_PREDICTIONS.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([
        {'method': 'Original-3 Direct', 'threshold': direct_threshold},
        {'method': 'Original-3 Soft Product', 'threshold': soft_threshold},
    ]).to_csv(out / 'ORIGINAL3_S42_SOFT_PRODUCT_THRESHOLDS.csv', index=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
