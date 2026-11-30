"""Locked external evaluation of SwinV2 MV Direct (3-seed mean) and Proposed Direct on Messidor-2, IDRiD and APTOS.

Mirrors evaluate_{messidor2,idrid,aptos}_proposed_locked_*.py: same manifests, MV caches, MaxViT prediction files,
batch/workers, BF16 inference and npz probability cache. Thresholds come only from the Validation lock written by
lock_swinv2_mv_direct_3seed_and_proposed_direct_validation_v1.py. External labels are used for scoring only.

Usage:  python evaluate_mv_direct_proposed_direct_external_locked_v1.py --dataset all   (or messidor2 / idrid / aptos)
"""
from __future__ import annotations
from pathlib import Path
import argparse, gc, hashlib, json, os, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss, log_loss
import run_swinv2_mv_equalmean_direct_multiseed_locked as mv_runner

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / 'locked_swinv2_mv_direct_3seed_and_proposed_direct_validation_v1' / 'MV_DIRECT_AND_PROPOSED_DIRECT_VALIDATION_LOCK.json'
SEEDS = [42, 1234, 2025]; BATCH = 4; WORKERS = 4
MV_DIRS = {42: 'outputs_swinv2_mv_equalmean_direct_s42_v2opt_b4w4a4_batched',
           1234: 'outputs_swinv2_mv_equalmean_direct_s1234_v1_b4w4a4_batched',
           2025: 'outputs_swinv2_mv_equalmean_direct_s2025_v1_b4w4a4_batched'}
MAXVIT_EXTERNAL_DIRECT_THRESHOLD = 0.4975006282329559  # evaluation_external_*_20261024/EVALUATION_AUDIT_AND_RESULTS.json (reference row only)
DATASETS = {
    'messidor2': dict(name='Messidor-2', manifest='MESSIDOR2_EXTERNAL_MANIFEST_STEM_ALIGNED.csv',
                      maxvit='evaluation_external_messidor2_20261024/MAXVIT_MESSIDOR2_PREDICTIONS.csv',
                      cache=r'D:\EyePACS_CACHE\external\messidor2_mv_native_clahe_cache_v1', n=1744, pos=457, patients=874),
    'idrid': dict(name='IDRiD', manifest='IDRID_OFFICIAL_TEST_MANIFEST.csv',
                  maxvit='evaluation_external_idrid_official_test_20261024/MAXVIT_IDRID_OFFICIAL_TEST_PREDICTIONS.csv',
                  cache=r'D:\EyePACS_CACHE\external\idrid_official_test_mv_native_clahe_cache_v1', n=103, pos=64, patients=None),
    'aptos': dict(name='APTOS', manifest='APTOS_LOCKED_EXTERNAL_MANIFEST.csv',
                  maxvit='evaluation_external_aptos_20261024/MAXVIT_APTOS_PREDICTIONS.csv',
                  cache=r'D:\EyePACS_CACHE\external\aptos_mv_native_clahe_cache_v1', n=3662, pos=1487, patients=None),
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def ece(y, p, bins=15):
    e = np.linspace(0, 1, bins + 1); v = 0.
    for i in range(bins):
        m = (p >= e[i]) & ((p < e[i + 1]) if i < bins - 1 else (p <= e[i + 1]))
        if m.any(): v += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(v)


def met(y, p, t):
    z = (p >= t).astype(int); tn, fp, fn, tp = map(int, confusion_matrix(y, z, labels=[0, 1]).ravel())
    return {'threshold': float(t), 'n': len(y), 'accuracy': (tn + tp) / len(y), 'precision': tp / (tp + fp) if tp + fp else 0,
            'recall': tp / (tp + fn) if tp + fn else 0, 'specificity': tn / (tn + fp) if tn + fp else 0,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'auroc': float(roc_auc_score(y, p)), 'auprc': float(average_precision_score(y, p)),
            'brier': float(brier_score_loss(y, p)), 'nll': float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])), 'ece15': ece(y, p)}


def enrich(m, d, p, t, patient_level):
    z = (p >= t).astype(int)
    for g in range(5):
        q = d.dr_grade.astype(int).eq(g).to_numpy(); m[f'grade{g}_n'] = int(q.sum()); m[f'grade{g}_positive_rate'] = float(z[q].mean()) if q.any() else None
    if patient_level:
        q = pd.DataFrame({'pid': d.patient_id_external.astype(str), 'y': d.direct_target_geq2.astype(int), 'p': p}).groupby('pid').agg(y=('y', 'max'), p=('p', 'max'))
        pm = met(q.y.to_numpy(), q.p.to_numpy(), t)
        m.update(patient_n=len(q), patient_recall=pm['recall'], patient_specificity=pm['specificity'], patient_f1=pm['f1'], patient_fn=pm['fn'], patient_fp=pm['fp'])
    else:
        m.update(patient_n=None, patient_recall=None, patient_specificity=None, patient_f1=None, patient_fn=None, patient_fp=None)
    return m


def load_manifest(key, cfg):
    d = pd.read_csv(ROOT / cfg['manifest'])
    if key == 'messidor2':
        if 'dr_grade' not in d.columns and 'adjudicated_dr_grade' in d.columns: d = d.rename(columns={'adjudicated_dr_grade': 'dr_grade'})
        d = d[d.primary_eligible.astype(str).str.lower().isin(['true', '1'])].copy().reset_index(drop=True)
        if len(d) != cfg['n'] or d.patient_id_external.nunique() != cfg['patients'] or int(d.direct_target_geq2.sum()) != cfg['pos']:
            raise RuntimeError('Messidor-2 manifest audit failed')
    elif key == 'aptos':
        if 'image_id' not in d.columns:
            for c in ['image', 'id_code', 'image_name']:
                if c in d.columns: d = d.rename(columns={c: 'image_id'}); break
        d = d.copy().reset_index(drop=True)
        if len(d) != cfg['n'] or d.image_id.duplicated().any(): raise RuntimeError('APTOS manifest audit failed')
    else:
        d = d.copy().reset_index(drop=True)
        if len(d) != cfg['n'] or int(d.direct_target_geq2.sum()) != cfg['pos'] or d.image_id.duplicated().any(): raise RuntimeError('IDRiD manifest audit failed')
    for c in ['image_id', 'image_path', 'dr_grade', 'direct_target_geq2']:
        if c not in d.columns: raise KeyError(f'{cfg["name"]} manifest missing {c}')
    d['image_id'] = d.image_id.astype(str); d['image'] = d.image_id; d['original_image_path'] = d.image_path.astype(str)
    return d


def cache_path(out, seed): return out / 'intermediate' / f'mv_direct_{seed}.npz'


def load_cache(path, images, cksha):
    if not path.exists(): return None
    z = np.load(path, allow_pickle=False)
    if str(z['checkpoint_sha256']) != cksha or not np.array_equal(z['image_id'].astype(str), np.asarray(images, str)): return None
    p = z['probability'].astype(float)
    return p if len(p) == len(images) and np.isfinite(p).all() else None


def save_cache(path, p, images, cksha):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix('.npz.tmp')
    with open(tmp, 'wb') as f: np.savez_compressed(f, probability=p, image_id=np.asarray(images, str), checkpoint_sha256=np.asarray(cksha))
    tmp.replace(path)


def infer(seed, d, cache_dir, out):
    ck = ROOT / MV_DIRS[seed] / 'best_f1.pth'; cksha = sha(ck); cp = cache_path(out, seed)
    cached = load_cache(cp, d.image_id, cksha)
    if cached is not None: print(f'[CACHE] mv_direct_{seed}: reused', flush=True); return cached, ck, cksha, 'reused'
    payload = torch.load(ck, map_location='cpu', weights_only=False)
    model = mv_runner.SwinMVEqualMean('batched').cuda().eval(); model.load_state_dict(payload['model'])
    ds = mv_runner.MultiViewDataset(d, False, 'direct', cache_dir)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=WORKERS, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    p = np.empty(len(d), float)
    with torch.inference_mode():
        for x, _y, idx in dl:
            with torch.autocast('cuda', dtype=torch.bfloat16): z, _ = model(x.cuda(non_blocking=True))
            p[idx.numpy()] = torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
    save_cache(cp, p, d.image_id, cksha); del model; gc.collect(); torch.cuda.empty_cache()
    print(f'[CACHE] mv_direct_{seed}: computed', flush=True); return p, ck, cksha, 'computed'


def run_dataset(key, lock):
    cfg = DATASETS[key]; cache_dir = Path(cfg['cache'])
    if os.name == 'nt' and cache_dir.drive.upper() != 'D:': raise RuntimeError('Cache must be on D drive')
    if len(list(cache_dir.glob('*.png'))) != cfg['n']: raise RuntimeError(f'{cfg["name"]} cache must contain {cfg["n"]} PNGs')
    out = ROOT / f'evaluation_external_{key}_mv_direct_proposed_direct_locked_v1'
    d = load_manifest(key, cfg)
    maxp = ROOT / cfg['maxvit']; mx = pd.read_csv(maxp); mx['image_id'] = mx.image_id.astype(str)
    if 'p_direct_mean3' not in mx.columns: raise KeyError('MaxViT p_direct_mean3 missing')
    al = d.merge(mx[['image_id', 'p_direct_mean3']], on='image_id', how='left', validate='one_to_one')
    if al.p_direct_mean3.isna().any(): raise RuntimeError('MaxViT Direct alignment missing probabilities')
    t_mv = float(lock['thresholds']['swinv2_mv_direct_mean3']); t_pr = float(lock['thresholds']['proposed_direct'])
    probs = {}; ck_audit = {}; status = {}
    for s in SEEDS:
        p, ck, cksha, st = infer(s, d, cache_dir, out); probs[s] = p; ck_audit[f'swinv2_mv_direct_{s}'] = {'path': str(ck), 'sha256': cksha}; status[str(s)] = st
    mv = np.mean([probs[s] for s in SEEDS], axis=0); mxd = al.p_direct_mean3.to_numpy(float)
    w = lock['weights']; prop = float(w['maxvit_sv']) * mxd + float(w['swinv2_mv']) * mv
    y = d.direct_target_geq2.astype(int).to_numpy(); pl = cfg['patients'] is not None
    m_mv = enrich(met(y, mv, t_mv), d, mv, t_mv, pl); m_pr = enrich(met(y, prop, t_pr), d, prop, t_pr, pl)
    m_mx = enrich(met(y, mxd, MAXVIT_EXTERNAL_DIRECT_THRESHOLD), d, mxd, MAXVIT_EXTERNAL_DIRECT_THRESHOLD, pl)
    res = d.copy()
    for s in SEEDS: res[f'p_mv_direct_s{s}'] = probs[s]
    res['p_swinv2_mv_direct_mean3'] = mv; res['p_maxvit_sv_direct_mean3'] = mxd; res['p_proposed_direct'] = prop
    res['pred_swinv2_mv_direct'] = (mv >= t_mv).astype(int); res['pred_proposed_direct'] = (prop >= t_pr).astype(int)
    out.mkdir(exist_ok=True)
    res.to_csv(out / f'MV_DIRECT_PROPOSED_DIRECT_{key.upper()}_LOCKED_PREDICTIONS.csv', index=False, float_format='%.17g')
    mrows = [{'dataset': cfg['name'], 'model': 'SwinV2 MV', 'stage': 'Direct', **m_mv},
             {'dataset': cfg['name'], 'model': 'Proposed SV+MV', 'stage': 'Direct', **m_pr},
             {'dataset': cfg['name'], 'model': 'MaxViT SV (reference, should match locked table)', 'stage': 'Direct', **m_mx}]
    pd.DataFrame(mrows).to_csv(out / f'MV_DIRECT_PROPOSED_DIRECT_{key.upper()}_LOCKED_METRICS.csv', index=False)
    audit = {'decision': 'PASS', 'dataset': cfg['name'], 'n': len(d), 'positive': int(y.sum()), 'thresholds': {'swinv2_mv_direct_mean3': t_mv, 'proposed_direct': t_pr},
             'weights': w, 'manifest_sha256': sha(ROOT / cfg['manifest']), 'maxvit_predictions_sha256': sha(maxp), 'lock_sha256': sha(LOCK),
             'cache_root': str(cache_dir), 'checkpoints': ck_audit, 'prediction_cache': status, 'external_label_selection': False,
             'metrics': {'swinv2_mv_direct': m_mv, 'proposed_direct': m_pr, 'maxvit_sv_direct_reference': m_mx}}
    (out / 'EVALUATION_AUDIT_AND_RESULTS.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    (out / 'RUN_COMPLETE.json').write_text(json.dumps({'decision': 'PASS', 'completed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'output': str(out)}, indent=2), encoding='utf-8')
    print(f'[PASS] {cfg["name"]}: MV Direct F1={m_mv["f1"]:.4f} R={m_mv["recall"]:.4f} AUC={m_mv["auroc"]:.4f} | Proposed Direct F1={m_pr["f1"]:.4f} R={m_pr["recall"]:.4f} AUC={m_pr["auroc"]:.4f}', flush=True)
    return mrows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', choices=['all', *DATASETS], default='all'); a = ap.parse_args()
    if not LOCK.is_file(): raise FileNotFoundError(f'Run the Validation lock first: {LOCK}')
    lock = json.loads(LOCK.read_text(encoding='utf-8'))
    if lock.get('decision') != 'LOCKED_FOR_EXTERNAL_EVALUATION': raise RuntimeError('Lock file is not in the locked state')
    keys = list(DATASETS) if a.dataset == 'all' else [a.dataset]
    rows = []
    for k in keys: rows += run_dataset(k, lock)
    summary = pd.DataFrame(rows)[['dataset', 'model', 'stage', 'n', 'f1', 'recall', 'specificity', 'auroc', 'tp', 'fn', 'fp', 'tn', 'threshold']]
    name = 'MV_DIRECT_PROPOSED_DIRECT_EXTERNAL_SUMMARY.csv' if a.dataset == 'all' else f'MV_DIRECT_PROPOSED_DIRECT_EXTERNAL_SUMMARY_{a.dataset.upper()}.csv'
    summary.to_csv(ROOT / name, index=False)
    print(f'[SUMMARY] {ROOT / name}')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    import multiprocessing as mp; mp.freeze_support(); main()
