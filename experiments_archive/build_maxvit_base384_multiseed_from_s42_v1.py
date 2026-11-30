from pathlib import Path
import re, hashlib, json, py_compile

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'run_maxvit_base384_direct_s42_b8w4_v1.py'
if not SRC.exists():
    raise FileNotFoundError(f'Missing locked Seed42 runner: {SRC}')

src = SRC.read_text(encoding='utf-8')
required = [
    'MAXVIT_BASE384_DIRECT_S42_B8W4_V1',
    'outputs_maxvit_base384_direct_s42_b8w4_v1',
    'SEED=42',
]
missing = [x for x in required if x not in src.replace(' ', '')]
# Tolerate spacing around SEED while strictly checking lineage strings.
if required[0] not in src or required[1] not in src or not re.search(r'\bSEED\s*=\s*42\b', src):
    raise RuntimeError('Seed42 source runner does not match the expected locked lineage.')

source_sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
created = []
for seed in (1234, 2025):
    txt = src
    txt = txt.replace('MAXVIT_BASE384_DIRECT_S42_B8W4_V1', f'MAXVIT_BASE384_DIRECT_S{seed}_B8W4_V1')
    txt = txt.replace('outputs_maxvit_base384_direct_s42_b8w4_v1', f'outputs_maxvit_base384_direct_s{seed}_b8w4_v1')
    txt, n = re.subn(r'\bSEED\s*=\s*42\b', f'SEED={seed}', txt, count=1)
    if n != 1:
        raise RuntimeError(f'Failed to replace exactly one SEED declaration for seed {seed}.')
    dst = ROOT / f'run_maxvit_base384_direct_s{seed}_b8w4_v1.py'
    dst.write_text(txt, encoding='utf-8')
    py_compile.compile(str(dst), doraise=True)
    created.append({'seed': seed, 'runner': dst.name, 'sha256': hashlib.sha256(dst.read_bytes()).hexdigest()})

lock = {
    'protocol': 'MAXVIT_BASE384_DIRECT_MULTI_SEED_EXTENSION_V1',
    'source_runner': SRC.name,
    'source_runner_sha256': source_sha,
    'source_seed_completed': 42,
    'additional_seeds': [1234, 2025],
    'model': 'maxvit_base_tf_384.in21k_ft_in1k',
    'input_size': 384,
    'batch_size': 8,
    'workers': 4,
    'max_epochs': 50,
    'warmup_epochs': 5,
    'patience': 10,
    'selection': 'best Validation F1 within each seed',
    'protected_internal_access': False,
    'protected_external_access': False,
    'created': created,
    'next_after_training': [
        'align three Validation prediction files',
        'compute arithmetic mean probability across seeds 42, 1234, 2025',
        'select one exact-F1 threshold on the three-seed mean Validation probability',
        'lock checkpoints, mean-probability rule, and threshold',
        'run one locked Internal inference for the completed three-seed system'
    ]
}
(ROOT / 'MAXVIT_BASE384_MULTI_SEED_EXTENSION_V1_PROTOCOL_LOCK.json').write_text(
    json.dumps(lock, indent=2, ensure_ascii=False), encoding='utf-8'
)
print(json.dumps(lock, indent=2, ensure_ascii=False))
