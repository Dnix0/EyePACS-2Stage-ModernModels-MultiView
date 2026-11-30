from pathlib import Path
import re, json, hashlib, py_compile

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'run_swinv2_base_direct_s42_b16w2_v1.py'
SEEDS=[1234,2025]

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def replace_once(text, old, new, label):
    n=text.count(old)
    if n!=1: raise RuntimeError(f'{label}: expected exactly one occurrence, got {n}: {old}')
    return text.replace(old,new,1)

def main():
    if not SRC.exists(): raise FileNotFoundError(SRC)
    src=SRC.read_text(encoding='utf-8')
    required=[
        'SWINV2_BASE_DIRECT_S42_B16W2_V1',
        'outputs_swinv2_base_direct_s42_b16w2_v1'
    ]
    for x in required:
        if x not in src: raise RuntimeError(f'Official Seed42 runner signature missing: {x}')
    outputs=[]
    for seed in SEEDS:
        t=src
        t=replace_once(t,'SWINV2_BASE_DIRECT_S42_B16W2_V1',f'SWINV2_BASE_DIRECT_S{seed}_B16W2_V1','protocol')
        t=replace_once(t,'outputs_swinv2_base_direct_s42_b16w2_v1',f'outputs_swinv2_base_direct_s{seed}_b16w2_v1','output directory')
        # Support either literal SEED=42 or SEED = 42.
        t,n=re.subn(r'(?m)^SEED\s*=\s*42\s*$',f'SEED={seed}',t,count=1)
        if n!=1: raise RuntimeError(f'seed declaration: expected one SEED=42, got {n}')
        dst=ROOT/f'run_swinv2_base_direct_s{seed}_b16w2_v1.py'
        dst.write_text(t,encoding='utf-8')
        py_compile.compile(str(dst),doraise=True)
        outputs.append({'seed':seed,'runner':str(dst),'sha256':sha(dst)})
    lock={
        'protocol':'SWINV2_BASE_MULTI_SEED_EXTENSION_V1',
        'source_runner':str(SRC),
        'source_sha256':sha(SRC),
        'seeds':[42,1234,2025],
        'changed_fields':['seed','protocol name','output directory'],
        'unchanged':['model','input size','batch','workers','precision','optimizer','learning rate','weight decay','warm-up','max epochs','patience','loss','augmentation','checkpoint selection','threshold policy','resume behavior'],
        'internal_access':False,
        'external_access':False,
        'generated':outputs
    }
    (ROOT/'SWINV2_BASE_MULTI_SEED_EXTENSION_V1_PROTOCOL_LOCK.json').write_text(json.dumps(lock,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(lock,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
