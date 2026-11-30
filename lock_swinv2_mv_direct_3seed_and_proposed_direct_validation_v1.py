"""Validation-only lock for SwinV2 Multi-View Direct (3-seed mean) and Proposed Direct (MaxViT SV + SwinV2 MV, 0.50:0.50).

Inputs (Validation only, N=7,026):
  - SwinV2 MV Direct best_f1_validation_predictions for seeds 42, 1234, 2025
  - MaxViT SV Direct 3-seed mean probability (p_maxvit_mean3) from the locked Ensemble-2 Validation rows
Rules (pre-specified, no search):
  - SwinV2 MV Direct = equal mean of the three seed probabilities
  - Proposed Direct  = 0.5 * MaxViT SV Direct mean3 + 0.5 * SwinV2 MV Direct mean3 (same weights as the locked Proposed two-stage)
  - Threshold policy = exact unique F1, then recall, then lower threshold (same as all locked runners)
Internal test, independent holdout and external labels are not read.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
import run_swinv2_mv_equalmean_direct_multiseed_locked as mv_runner

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'locked_swinv2_mv_direct_3seed_and_proposed_direct_validation_v1'
SEEDS = [42, 1234, 2025]
MV_DIRS = {
    42: ROOT / 'outputs_swinv2_mv_equalmean_direct_s42_v2opt_b4w4a4_batched',
    1234: ROOT / 'outputs_swinv2_mv_equalmean_direct_s1234_v1_b4w4a4_batched',
    2025: ROOT / 'outputs_swinv2_mv_equalmean_direct_s2025_v1_b4w4a4_batched',
}
PRED_NAMES = ['best_f1_validation_predictions.csv', 'best_f1_validation_predictions_swin_d.csv']
MAXVIT_VAL = ROOT / 'ensemble2_locked_outputs_20261109' / 'NEW2_VALIDATION_ROW_PREDICTIONS.csv'
MAXVIT_DIRECT_VAL_THRESHOLD = 0.4974582865834236   # ENSEMBLE2_VALIDATION_LOCK_METRICS.csv, maxvit_direct
MAXVIT_DIRECT_VAL_F1 = 0.833398361295357
NEW2_DIRECT_VAL_F1 = 0.8311180609851446            # reference only (direct_ensemble2)
WEIGHTS = {'maxvit_sv': 0.5, 'swinv2_mv': 0.5}
ALIGN_COLS = ['patient_id', 'eye', 'dr_grade', 'direct_target_geq2']


def sha(p: Path):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def find_pred(seed):
    d = MV_DIRS[seed]
    for n in PRED_NAMES:
        if (d / n).is_file():
            return d / n
    raise FileNotFoundError(f'No validation prediction CSV for seed {seed} in {d}')


def check_run(seed):
    d = MV_DIRS[seed]
    rc = d / 'RUN_COMPLETE.json'
    if not rc.is_file():
        raise FileNotFoundError(f'RUN_COMPLETE.json missing for seed {seed}: {d}')
    r = json.loads(rc.read_text(encoding='utf-8'))
    if r.get('decision') != 'PASS':
        raise RuntimeError(f'seed {seed} run decision is {r.get("decision")}')
    cfg = r['config']
    if int(cfg['seed']) != seed or cfg.get('smoke'):
        raise RuntimeError(f'seed {seed} config mismatch: seed={cfg.get("seed")} smoke={cfg.get("smoke")}')
    if (cfg['batch'], cfg['accum_steps'], cfg['forward_mode'], cfg['fusion'], cfg['views']) != (4, 4, 'batched', 'equal_feature_mean', 5):
        raise RuntimeError(f'seed {seed} recipe differs from the locked MV recipe')
    return {'run_complete': str(rc), 'best_epoch': r['best'].get('epoch'), 'protocol': cfg['protocol'],
            'manifest_sha256': cfg['manifest_sha256'], 'checkpoint': str(d / 'best_f1.pth')}


def main():
    run_info = {s: check_run(s) for s in SEEDS}
    if len({v['manifest_sha256'] for v in run_info.values()}) != 1:
        raise RuntimeError('Seeds were trained on different manifests')
    frames = {}
    for s in SEEDS:
        p = find_pred(s)
        d = pd.read_csv(p)
        if len(d) != 7026 or d.image.duplicated().any():
            raise RuntimeError(f'seed {s}: expected 7026 unique validation rows, got {len(d)}')
        if 'direct_target_geq2' not in d.columns:  # seed-42 v2opt runner did not write this column; its y_true is the Direct target
            d['direct_target_geq2'] = d.y_true.astype(int)
        if not (d.y_true.astype(int) == d.direct_target_geq2.astype(int)).all():
            raise RuntimeError(f'seed {s}: y_true is not the Direct target')
        if not ((d.dr_grade.astype(int) >= 2).astype(int) == d.y_true.astype(int)).all():
            raise RuntimeError(f'seed {s}: y_true does not equal Grade>=2')
        frames[s] = d.set_index('image')
        run_info[s]['predictions'] = str(p)
        run_info[s]['predictions_sha256'] = sha(p)
    base = frames[SEEDS[0]]
    for s in SEEDS[1:]:
        f = frames[s].reindex(base.index)
        if f.probability.isna().any():
            raise RuntimeError(f'seed {s}: image set differs from seed {SEEDS[0]}')
        for c in ALIGN_COLS:
            if not (f[c].astype(str).to_numpy() == base[c].astype(str).to_numpy()).all():
                raise RuntimeError(f'seed {s}: column {c} misaligned')
    al = base[ALIGN_COLS].copy()
    for s in SEEDS:
        al[f'p_mv_direct_s{s}'] = frames[s].reindex(base.index).probability.astype(float).to_numpy()
    al['p_swinv2_mv_direct_mean3'] = al[[f'p_mv_direct_s{s}' for s in SEEDS]].mean(axis=1)

    mx = pd.read_csv(MAXVIT_VAL)
    mx['key'] = mx.key.astype(str)
    al['key'] = al.patient_id.astype(str) + '|' + al.eye.astype(str)
    if al.key.duplicated().any():
        raise RuntimeError('patient|eye key not unique in MV validation rows')
    al = al.reset_index().merge(mx[['key', 'direct_target_geq2', 'dr_grade', 'p_maxvit_mean3']].rename(
        columns={'direct_target_geq2': 'y_mx', 'dr_grade': 'g_mx', 'p_maxvit_mean3': 'p_maxvit_sv_direct_mean3'}),
        on='key', how='left', validate='one_to_one')
    if al.p_maxvit_sv_direct_mean3.isna().any():
        raise RuntimeError('MaxViT validation rows missing after alignment')
    if not ((al.y_mx.astype(int) == al.direct_target_geq2.astype(int)).all() and (al.g_mx.astype(int) == al.dr_grade.astype(int)).all()):
        raise RuntimeError('MaxViT/MV target or grade misaligned')
    al = al.drop(columns=['y_mx', 'g_mx'])

    y = al.direct_target_geq2.astype(int).to_numpy()
    g = al.dr_grade.astype(int).to_numpy()
    pid = al.patient_id.astype(str).to_numpy()
    mxp = al.p_maxvit_sv_direct_mean3.to_numpy(float)
    mx_check = mv_runner.metrics(y, mxp, MAXVIT_DIRECT_VAL_THRESHOLD, g, pid)
    if abs(mx_check['f1'] - MAXVIT_DIRECT_VAL_F1) > 1e-9:
        raise RuntimeError(f'MaxViT Direct validation reproduction failed: {mx_check["f1"]}')

    rows = []
    for s in SEEDS:
        p = al[f'p_mv_direct_s{s}'].to_numpy(float)
        t = mv_runner.exact_threshold(y, p)
        rows.append({'method': f'swinv2_mv_direct_s{s}', **mv_runner.metrics(y, p, t, g, pid)})
    mvp = al.p_swinv2_mv_direct_mean3.to_numpy(float)
    t_mv = mv_runner.exact_threshold(y, mvp)
    m_mv = mv_runner.metrics(y, mvp, t_mv, g, pid)
    rows.append({'method': 'swinv2_mv_direct_mean3', **m_mv})
    prop = WEIGHTS['maxvit_sv'] * mxp + WEIGHTS['swinv2_mv'] * mvp
    al['p_proposed_direct'] = prop
    t_pr = mv_runner.exact_threshold(y, prop)
    m_pr = mv_runner.metrics(y, prop, t_pr, g, pid)
    rows.append({'method': 'proposed_direct_equal_50_50', **m_pr})
    rows.append({'method': 'maxvit_sv_direct_mean3_reference', **mx_check})
    al['pred_swinv2_mv_direct_mean3'] = (mvp >= t_mv).astype(int)
    al['pred_proposed_direct'] = (prop >= t_pr).astype(int)

    OUT.mkdir(exist_ok=True)
    al.to_csv(OUT / 'MV_DIRECT_AND_PROPOSED_DIRECT_VALIDATION_ALIGNED_PREDICTIONS.csv', index=False, float_format='%.17g')
    pd.DataFrame(rows).to_csv(OUT / 'MV_DIRECT_AND_PROPOSED_DIRECT_VALIDATION_METRICS.csv', index=False)
    lock = {
        'decision': 'LOCKED_FOR_EXTERNAL_EVALUATION',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'scope': 'Validation only (N=7026); no internal-test, holdout or external labels used',
        'configuration': {
            'swinv2_mv_direct': 'mean_s p_mv_direct_s, s in {42,1234,2025}',
            'proposed_direct': '0.5*p_maxvit_sv_direct_mean3 + 0.5*p_swinv2_mv_direct_mean3',
            'threshold_policy': 'exact unique F1 then recall then lower threshold',
        },
        'weights': WEIGHTS,
        'thresholds': {'swinv2_mv_direct_mean3': t_mv, 'proposed_direct': t_pr,
                       'maxvit_sv_direct_mean3_reference': MAXVIT_DIRECT_VAL_THRESHOLD},
        'validation_reference': {'swinv2_mv_direct_mean3': m_mv, 'proposed_direct': m_pr,
                                 'new2_direct_f1_reference': NEW2_DIRECT_VAL_F1},
        'runs': {str(k): v for k, v in run_info.items()},
        'maxvit_validation_source': {'path': str(MAXVIT_VAL), 'sha256': sha(MAXVIT_VAL)},
        'prohibited': ['No threshold or weight reselection on external labels'],
    }
    (OUT / 'MV_DIRECT_AND_PROPOSED_DIRECT_VALIDATION_LOCK.json').write_text(json.dumps(lock, indent=2), encoding='utf-8')
    print(json.dumps({'PASS': True, 'output': str(OUT), 'thresholds': lock['thresholds'],
                      'mv_direct_f1': m_mv['f1'], 'mv_direct_auroc': m_mv['auroc'],
                      'proposed_direct_f1': m_pr['f1'], 'proposed_direct_auroc': m_pr['auroc']}, indent=2))


if __name__ == '__main__':
    main()
