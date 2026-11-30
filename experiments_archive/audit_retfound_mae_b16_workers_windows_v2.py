import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'data' / 'manifests' / 'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT = ROOT / 'analysis_retfound_mae_b16_workers_windows_v2'
OUT.mkdir(exist_ok=True)

BATCH = 16
WORKERS = [0, 2, 4, 8]
REPEATS = 3
WARMUP_BATCHES = 10
MEASURE_BATCHES = 120
GPU_IMAGES_PER_SEC = 94.81828165781964


def resolve_image_path(row):
    for col in ['image_path', 'cached_path', 'path', 'filepath', 'file_path']:
        if col in row.index:
            value = str(row[col]).strip()
            if value and value.lower() != 'nan':
                path = Path(value)
                if not path.is_absolute():
                    path = ROOT / path
                return path
    raise KeyError('No usable image path column')


# Module-level class is required for Windows spawn multiprocessing.
class RETFoundLoaderDataset:
    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(
                224,
                scale=(0.8, 1.0),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        from PIL import Image
        row = self.dataframe.iloc[index]
        path = resolve_image_path(row)
        with Image.open(path) as image:
            image = image.convert('RGB')
            tensor = self.transform(image)
        return tensor


def worker_init_fn(worker_id):
    import random
    import numpy as np
    import torch
    seed = 2026 + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_train_dataframe():
    import pandas as pd
    data = pd.read_csv(MANIFEST)
    split_col = 'split' if 'split' in data.columns else 'set'
    train = data[data[split_col].astype(str).str.lower().isin(['train', 'training'])].copy()
    if len(train) == 0:
        raise RuntimeError('No train rows in manifest')
    for col in ['image_path', 'cached_path', 'path', 'filepath', 'file_path']:
        if col in train.columns:
            return train
    raise KeyError('Manifest has no recognized image path column')


def run_one(workers, repeat):
    import numpy as np
    import torch

    record = {
        'batch_size': BATCH,
        'workers': workers,
        'repeat': repeat,
        'status': 'UNKNOWN',
    }
    try:
        dataframe = load_train_dataframe()
        dataset = RETFoundLoaderDataset(dataframe)
        generator = torch.Generator().manual_seed(2026 + repeat)
        kwargs = dict(
            dataset=dataset,
            batch_size=BATCH,
            shuffle=True,
            num_workers=workers,
            pin_memory=True,
            drop_last=True,
            generator=generator,
            worker_init_fn=worker_init_fn,
        )
        if workers > 0:
            kwargs.update(persistent_workers=True, prefetch_factor=2)

        start = time.perf_counter()
        loader = torch.utils.data.DataLoader(**kwargs)
        iterator = iter(loader)
        startup_sec = time.perf_counter() - start

        times = []
        images = 0
        total = WARMUP_BATCHES + MEASURE_BATCHES
        for step in range(total):
            begin = time.perf_counter()
            batch = next(iterator)
            elapsed = time.perf_counter() - begin
            if step >= WARMUP_BATCHES:
                times.append(elapsed)
                images += len(batch)
            del batch

        record.update(
            status='PASS',
            startup_sec=float(startup_sec),
            steady_batch_sec_median=float(np.median(times)),
            steady_batch_sec_mean=float(np.mean(times)),
            steady_batch_sec_std=float(np.std(times, ddof=1)),
            images_per_sec=float(images / sum(times)),
            images=images,
            batches=len(times),
            gpu_images_per_sec=GPU_IMAGES_PER_SEC,
            supply_ratio=float((images / sum(times)) / GPU_IMAGES_PER_SEC),
        )
    except StopIteration:
        record.update(status='ERROR', error='Dataset exhausted before benchmark completed')
    except Exception as exc:
        record.update(status='ERROR', error=repr(exc), traceback=traceback.format_exc())
    return record


def child_main(args):
    print(json.dumps(run_one(args.workers, args.repeat), ensure_ascii=False))


def parent_main():
    import pandas as pd
    import subprocess

    raw = []
    for workers in WORKERS:
        for repeat in range(REPEATS):
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                '--mode', 'child',
                '--workers', str(workers),
                '--repeat', str(repeat),
            ]
            completed = subprocess.run(command, capture_output=True, text=True)
            json_lines = [line for line in completed.stdout.splitlines() if line.strip().startswith('{')]
            if json_lines:
                result = json.loads(json_lines[-1])
            else:
                result = {
                    'batch_size': BATCH,
                    'workers': workers,
                    'repeat': repeat,
                    'status': 'SUBPROCESS_ERROR',
                    'returncode': completed.returncode,
                    'stdout': completed.stdout,
                    'stderr': completed.stderr,
                }
            raw.append(result)

    raw_df = pd.DataFrame(raw)
    raw_df.to_csv(OUT / 'worker_benchmark_raw.csv', index=False)

    passed = raw_df[raw_df['status'] == 'PASS'].copy()
    if len(passed) == 0:
        summary = pd.DataFrame()
        decision = 'FAIL_NO_VALID_WORKER_RESULT'
        recommendation = None
    else:
        summary = passed.groupby(['batch_size', 'workers'], as_index=False).agg(
            loader_ips_mean=('images_per_sec', 'mean'),
            loader_ips_std=('images_per_sec', 'std'),
            supply_ratio_mean=('supply_ratio', 'mean'),
            startup_sec_mean=('startup_sec', 'mean'),
            steady_batch_sec_mean=('steady_batch_sec_mean', 'mean'),
        )
        eligible = summary[summary['supply_ratio_mean'] >= 2.0].sort_values('workers')
        if len(eligible):
            selected = eligible.iloc[0]
            reason = 'smallest worker count supplying at least 2x measured GPU throughput'
        else:
            selected = summary.sort_values(['loader_ips_mean', 'workers'], ascending=[False, True]).iloc[0]
            reason = 'no worker count reached 2x GPU throughput; selected highest loader throughput'
        recommendation = {
            'batch_size': BATCH,
            'workers': int(selected['workers']),
            'loader_ips_mean': float(selected['loader_ips_mean']),
            'supply_ratio_mean': float(selected['supply_ratio_mean']),
            'rule': reason,
            'requires_full_seed42_validation': True,
            'do_not_change_lr_or_training_recipe_simultaneously': True,
        }
        decision = 'PASS_TO_SEED42_PROTOCOL_LOCK'

    summary.to_csv(OUT / 'worker_benchmark_summary.csv', index=False)
    audit = {
        'protocol': 'RETFOUND_MAE_NATURECFP_B16_WORKERS_WINDOWS_AUDIT_V2',
        'batch_size': BATCH,
        'gpu_images_per_sec_reference': GPU_IMAGES_PER_SEC,
        'worker_candidates': WORKERS,
        'repeats': REPEATS,
        'warmup_batches': WARMUP_BATCHES,
        'measure_batches': MEASURE_BATCHES,
        'raw_results': raw,
        'recommendation': recommendation,
        'decision': decision,
        'data_access': {
            'train': True,
            'validation': False,
            'internal_test': False,
            'external_holdout': False,
        },
    }
    (OUT / 'RETFOUND_MAE_B16_WORKERS_WINDOWS_AUDIT_V2.json').write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print('OUTPUT=', OUT)


if __name__ == '__main__':
    mp.freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['parent', 'child'], default='parent')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--repeat', type=int, default=0)
    args = parser.parse_args()
    if args.mode == 'child':
        child_main(args)
    else:
        parent_main()
