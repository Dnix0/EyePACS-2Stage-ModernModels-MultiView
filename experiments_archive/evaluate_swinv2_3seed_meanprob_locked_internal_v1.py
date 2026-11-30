from __future__ import annotations
import hashlib, json, random, time, traceback, multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import timm
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parent
MODEL_NAME = 'swinv2_base_window12to16_192to256.ms_in22k_ft_in1k'
SEEDS = [42, 1234, 2025]
RUN_DIRS = {s: ROOT / f'outputs_swinv2_base_direct_s{s}_b16w2_v1' for s in SEEDS}
CKPTS = {s: RUN_DIRS[s] / 'best_f1.pth' for s in SEEDS}
VAL_ANALYSIS = ROOT / 'analysis_swinv2_base_3seed_meanprob_validation_v1' / 'SWINV2_BASE_3SEED_MEANPROB_VALIDATION_ANALYSIS.json'
MANIFEST = ROOT / 'data' / 'manifests' / 'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT = ROOT / 'evaluation_swinv2_base_3seed_meanprob_locked_internal_v1'
OUT.mkdir(exist_ok=True)
OUT_CSV = OUT / 'SWINV2_BASE_3SEED_MEANPROB_INTERNAL_LOCKED.csv'
OUT_JSON = OUT / 'SWINV2_BASE_3SEED_MEANPROB_INTERNAL_LOCKED_METRICS.json'
INPUT_SIZE = 256
BATCH = 16
WORKERS = 2

class EyeDataset(Dataset):
    def __init__(self, df, tfm): self.df = df.reset_index(drop=True); self.tfm = tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = self.tfm(Image.open(r['_path']).convert('RGB'))
        return x, i

def sha256(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def pick(df, names, required=True):
    for x in names:
        if x in df.columns: return x
    if required: raise KeyError(f'Missing columns among {names}')
    return None

def worker_init(worker_id):
    seed = 20261009 + worker_id
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def metrics(y, p, threshold):
    q = (p >= threshold).astype(np.int64)
    tn, fp, fn, tp = map(int, confusion_matrix(y, q, labels=[0, 1]).ravel())
    return {
        'n': int(len(y)), 'threshold': float(threshold),
        'accuracy': float((tn + tp) / len(y)),
        'precision': float(tp / (tp + fp)) if tp + fp else 0.0,
        'recall': float(tp / (tp + fn)) if tp + fn else 0.0,
        'specificity': float(tn / (tn + fp)) if tn + fp else 0.0,
        'f1': float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        'auroc': float(roc_auc_score(y, p)),
        'brier': float(brier_score_loss(y, p)),
        'nll': float(log_loss(y, p, labels=[0, 1])),
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
    }

def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1); total = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i+1] if i < bins-1 else p <= edges[i+1])
        if mask.any(): total += float(mask.mean() * abs(y[mask].mean() - p[mask].mean()))
    return total

def load_state(model, path):
    obj = torch.load(path, map_location='cpu', weights_only=False)
    state = obj.get('model', obj.get('state_dict', obj)) if isinstance(obj, dict) else obj
    clean = {}
    for k, v in state.items():
        clean[k[7:] if k.startswith('module.') else k] = v
    model.load_state_dict(clean, strict=True)

def main():
    report = {
        'protocol': 'SWINV2_BASE_3SEED_MEANPROB_LOCKED_INTERNAL_V1',
        'decision': 'FAIL', 'seeds': SEEDS,
        'internal_access': True, 'external_access': False,
        'internal_threshold_search': False, 'internal_calibration_fit': False,
    }
    try:
        if OUT_JSON.exists():
            old = json.loads(OUT_JSON.read_text(encoding='utf-8'))
            if old.get('decision') == 'PASS_LOCKED_INTERNAL_COMPLETE':
                print(json.dumps(old, indent=2, ensure_ascii=False)); print('[LOCKED] Existing completed result preserved.'); return
        for p in [VAL_ANALYSIS, MANIFEST, *CKPTS.values()]:
            if not p.exists(): raise FileNotFoundError(p)
        val = json.loads(VAL_ANALYSIS.read_text(encoding='utf-8'))
        threshold = float(val.get('threshold', val.get('image_level', {}).get('threshold', val.get('locked_threshold'))))
        if not (0 < threshold < 1): raise RuntimeError(f'Invalid locked Validation threshold: {threshold}')
        manifest = pd.read_csv(MANIFEST)
        if 'manifest_row' not in manifest: manifest = manifest.reset_index(names='manifest_row')
        split_col = pick(manifest, ['split', 'data_split'])
        path_col = pick(manifest, ['image_path', 'cached_path', 'path'])
        patient_col = pick(manifest, ['patient_id'])
        grade_col = pick(manifest, ['dr_grade', 'grade'])
        label_col = pick(manifest, ['direct_target_geq2', 'label_geq2', 'target_geq2', 'y_true'])
        eye_col = pick(manifest, ['eye'])
        image_col = pick(manifest, ['image_name'], required=False)
        internal_labels = {'internal_test', 'internal', 'test_internal'}
        df = manifest[manifest[split_col].astype(str).str.lower().isin(internal_labels)].copy()
        if len(df) != 3514: raise RuntimeError(f'Expected Internal n=3514, found {len(df)}')
        df['_path'] = df[path_col].astype(str); df['_y'] = df[label_col].astype(int)
        if image_col is None:
            df['image_name'] = df['_path'].map(lambda x: Path(x).name); image_col = 'image_name'
        tfm = T.Compose([
            T.Resize(284, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(INPUT_SIZE), T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        gen = torch.Generator().manual_seed(20261009)
        loader = DataLoader(EyeDataset(df, tfm), batch_size=BATCH, shuffle=False, num_workers=WORKERS,
                            pin_memory=True, persistent_workers=True, prefetch_factor=2,
                            worker_init_fn=worker_init, generator=gen)
        probs = {}
        runtime = {}
        for seed in SEEDS:
            model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1, drop_path_rate=0.2).cuda().eval()
            load_state(model, CKPTS[seed])
            p = np.empty(len(df), dtype=np.float64); t0 = time.time()
            with torch.no_grad():
                for x, idx in loader:
                    with torch.autocast('cuda', dtype=torch.bfloat16): logits = model(x.cuda(non_blocking=True))
                    p[idx.numpy()] = torch.sigmoid(logits.float()).cpu().numpy().reshape(-1)
            probs[seed] = p; runtime[str(seed)] = time.time() - t0
            del model; torch.cuda.empty_cache()
        mean_p = np.mean(np.vstack([probs[s] for s in SEEDS]), axis=0)
        y = df['_y'].to_numpy(np.int64); pred = (mean_p >= threshold).astype(np.int64)
        out = pd.DataFrame({
            'manifest_row': df['manifest_row'].to_numpy(),
            'patient_id': df[patient_col].to_numpy(), 'eye': df[eye_col].astype(str).to_numpy(),
            'dr_grade': df[grade_col].astype(int).to_numpy(), 'image_name': df[image_col].astype(str).to_numpy(),
            'image_path': df[path_col].astype(str).to_numpy(), 'y_true': y,
            'probability_s42': probs[42], 'probability_s1234': probs[1234], 'probability_s2025': probs[2025],
            'probability_mean': mean_p, 'prediction_mean': pred,
        })
        out.to_csv(OUT_CSV, index=False, float_format='%.17g')
        image_met = metrics(y, mean_p, threshold); image_met['ece15'] = ece(y, mean_p)
        grade_summary = []
        for grade, sub in out.groupby('dr_grade'):
            pos = sub['prediction_mean'].to_numpy(np.int64)
            grade_summary.append({
                'grade': int(grade), 'n': int(len(sub)), 'predicted_positive': int(pos.sum()),
                'positive_rate_or_recall': float(pos.mean()),
                'fn': int((1-pos).sum()) if int(grade) >= 2 else None,
            })
        pt = out.groupby('patient_id').agg(y_true=('y_true','max'), probability=('probability_mean','max'))
        patient_met = metrics(pt.y_true.to_numpy(np.int64), pt.probability.to_numpy(float), threshold)
        patient_met['ece15'] = ece(pt.y_true.to_numpy(np.int64), pt.probability.to_numpy(float))
        typ = out.groupby('patient_id').agg(positive_eyes=('y_true','sum'), probability=('probability_mean','max'))
        subgroups = {}
        for k, name in [(1, 'unilateral_positive'), (2, 'bilateral_positive')]:
            sub = typ[typ.positive_eyes == k]; q = sub.probability.to_numpy() >= threshold
            subgroups[name] = {'n': int(len(sub)), 'recall': float(q.mean()), 'fn': int((~q).sum())}
        corr = {}
        for a, b in [(42,1234),(42,2025),(1234,2025)]: corr[f'{a}_{b}'] = float(np.corrcoef(probs[a], probs[b])[0,1])
        report.update({
            'decision': 'PASS_LOCKED_INTERNAL_COMPLETE', 'model': MODEL_NAME,
            'locked_validation_threshold': threshold, 'aggregation': 'arithmetic_mean_probability',
            'runtime_seconds_by_seed': runtime, 'image_level': image_met,
            'grade_summary': grade_summary, 'patient_max': patient_met, 'patient_subgroups': subgroups,
            'seed_probability_correlation': corr,
            'lineage': {
                'validation_analysis_sha256': sha256(VAL_ANALYSIS), 'manifest_sha256': sha256(MANIFEST),
                'checkpoint_sha256': {str(s): sha256(CKPTS[s]) for s in SEEDS},
                'prediction_sha256': sha256(OUT_CSV),
            },
            'selection_rule': 'Validation-locked threshold only; no Internal optimization',
        })
    except Exception as exc:
        report['fatal_error'] = repr(exc); report['traceback'] = traceback.format_exc()
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False)); print('OUTPUT=', OUT)

if __name__ == '__main__':
    mp.freeze_support(); main()
