from pathlib import Path
import argparse, hashlib, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / 'data' / 'manifests' / 'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
ALLOWED_SPLITS = {'train', 'val', 'internal_test', 'external_holdout'}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def require_d_drive(path: Path) -> Path:
    p = path.expanduser().resolve()
    if os.name == 'nt' and p.drive.upper() != 'D:':
        raise RuntimeError(f'CACHE_ROOT must be on D drive, got: {p}')
    if os.name != 'nt':
        print(f'[WARN] Non-Windows validation mode; D-drive check skipped for {p}')
    return p

def atomic_save_png(rgb: np.ndarray, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + f'.{os.getpid()}.tmp')
    try:
        Image.fromarray(rgb).save(tmp, format='PNG', compress_level=3)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

def process_row(image: str, source: str, output: Path) -> str:
    dst = output / f'{Path(str(image)).stem}.png'
    if dst.exists():
        try:
            with Image.open(dst) as z:
                z.verify()
            return 'exists_verified'
        except Exception:
            dst.unlink(missing_ok=True)
    src = Path(str(source))
    if not src.is_file():
        raise FileNotFoundError(f'Source image not found: {src}')
    with Image.open(src) as z:
        arr = np.asarray(z.convert('RGB'))
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    rgb = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    atomic_save_png(rgb, dst)
    return 'created'

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    ap.add_argument('--output', required=True, help='Absolute D-drive cache path')
    ap.add_argument('--splits', nargs='+', required=True, choices=sorted(ALLOWED_SPLITS))
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--min-free-gb', type=float, default=10.0)
    args = ap.parse_args()

    manifest = Path(args.manifest).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f'Manifest not found: {manifest}')
    output = require_d_drive(Path(args.output))
    output.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(output).free / (1024 ** 3)
    if free_gb < args.min_free_gb:
        raise RuntimeError(f'Insufficient free space on cache drive: {free_gb:.2f} GB < {args.min_free_gb:.2f} GB')

    df = pd.read_csv(manifest)
    required = {'image', 'original_image_path', 'split', 'patient_id'}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise RuntimeError(f'Manifest missing columns: {sorted(missing_cols)}')
    df['split_norm'] = df['split'].astype(str).str.lower().str.strip()
    selected = [s.lower() for s in args.splits]
    work = df[df['split_norm'].isin(selected)].copy()
    if work.empty:
        raise RuntimeError(f'No rows found for splits: {selected}')
    dup = work['image'].astype(str).map(lambda x: Path(x).stem).duplicated().sum()
    if dup:
        raise RuntimeError(f'Duplicate image stems in selected splits: {dup}')
    cross_split = df.groupby('patient_id')['split_norm'].nunique().gt(1).sum()
    if cross_split:
        raise RuntimeError(f'Patient split overlap detected: {cross_split} patients')

    source_missing = (~work['original_image_path'].astype(str).map(lambda x: Path(x).is_file())).sum()
    if source_missing:
        raise RuntimeError(f'Missing source images before build: {int(source_missing)}')

    counts = {'created': 0, 'exists_verified': 0, 'failed': 0}
    failures = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = {
            ex.submit(process_row, str(r.image), str(r.original_image_path), output): str(r.image)
            for r in work.itertuples(index=False)
        }
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                counts[fut.result()] += 1
            except Exception as e:
                counts['failed'] += 1
                failures.append({'image': futures[fut], 'error': repr(e)})
            if i % 500 == 0 or i == len(futures):
                print(f'[{i}/{len(futures)}] {counts}', flush=True)

    expected_names = {f'{Path(str(x)).stem}.png' for x in work['image']}
    actual_selected = {p.name for p in output.glob('*.png') if p.name in expected_names}
    missing_names = sorted(expected_names - actual_selected)
    split_counts = work.groupby('split_norm').size().astype(int).to_dict()
    result = {
        'decision': 'PASS' if not failures and not missing_names else 'FAIL',
        'splits': selected,
        'n_expected': len(expected_names),
        'split_counts': split_counts,
        'counts': counts,
        'n_missing_after_build': len(missing_names),
        'missing_examples': missing_names[:100],
        'output': str(output),
        'manifest': str(manifest),
        'manifest_sha256': sha256(manifest),
        'clahe': {'color_space': 'LAB', 'clip_limit': 2.0, 'tile_grid_size': [8, 8], 'png_compress_level': 3},
        'workers': args.workers,
        'free_gb_before': round(free_gb, 3),
        'elapsed_seconds': round(time.time() - started, 3),
        'failures': failures[:100],
    }
    tag = '__'.join(selected).upper()
    marker = output / f'CACHE_{tag}_COMPLETE.json'
    marker.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    audit = work[['image', 'patient_id', 'split_norm', 'original_image_path']].copy()
    audit['cache_path'] = audit['image'].astype(str).map(lambda x: str(output / f'{Path(x).stem}.png'))
    audit['cache_exists'] = audit['cache_path'].map(lambda x: Path(x).is_file())
    audit.to_csv(output / f'CACHE_{tag}_MANIFEST.csv', index=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result['decision'] == 'PASS' else 2

if __name__ == '__main__':
    raise SystemExit(main())
