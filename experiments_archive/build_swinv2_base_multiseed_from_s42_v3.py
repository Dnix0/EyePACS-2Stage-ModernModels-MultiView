from pathlib import Path
import re, json, hashlib, py_compile, difflib

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'run_swinv2_base_direct_s42_b16w2_v1.py'
SEEDS=[1234,2025]

def sha256(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def replace_exact_once(text, old, new, label):
    n=text.count(old)
    if n != 1:
        raise RuntimeError(f'{label}: expected 1 occurrence, found {n}: {old}')
    return text.replace(old,new,1)

def replace_regex_once(text, pattern, replacement, label):
    out,n=re.subn(pattern,replacement,text,count=1,flags=re.MULTILINE)
    if n != 1:
        raise RuntimeError(f'{label}: expected 1 occurrence, found {n}: {pattern}')
    return out

def main():
    if not SRC.exists(): raise FileNotFoundError(SRC)
    src=SRC.read_text(encoding='utf-8')
    required=['SWINV2_BASE_DIRECT_S42_B16W2_V1','outputs_swinv2_base_direct_s42_b16w2_v1','SEED=42;']
    for token in required:
        if token not in src: raise RuntimeError(f'Official Seed42 signature missing: {token}')
    generated=[]
    for seed in SEEDS:
        t=src
        t=replace_exact_once(t,'SWINV2_BASE_DIRECT_S42_B16W2_V1',f'SWINV2_BASE_DIRECT_S{seed}_B16W2_V1','protocol')
        t=replace_exact_once(t,'outputs_swinv2_base_direct_s42_b16w2_v1',f'outputs_swinv2_base_direct_s{seed}_b16w2_v1','output directory')
        t=replace_regex_once(t,r'\bSEED\s*=\s*42(?=\s*;)',f'SEED={seed}','inline seed declaration')
        t=replace_exact_once(t,'SwinV2 Base Direct Seed42 completed.',f'SwinV2 Base Direct Seed{seed} completed.','completion message')
        dst=ROOT/f'run_swinv2_base_direct_s{seed}_b16w2_v1.py'
        dst.write_text(t,encoding='utf-8')
        py_compile.compile(str(dst),doraise=True)
        # Verify that only four intended textual changes occurred.
        diff=list(difflib.unified_diff(src.splitlines(),t.splitlines(),lineterm=''))
        changed=[x for x in diff if x.startswith(('+','-')) and not x.startswith(('+++','---'))]
        if len(changed) != 8:
            raise RuntimeError(f'Unexpected diff size for seed {seed}: {len(changed)} changed lines; expected 8')
        generated.append({'seed':seed,'runner':dst.name,'sha256':sha256(dst),'changed_diff_lines':changed})
    lock={'protocol':'SWINV2_BASE_MULTI_SEED_EXTENSION_V3','source_runner':SRC.name,
          'source_sha256':sha256(SRC),'seeds':[42,1234,2025],
          'changed_fields':['inline SEED value','protocol name','output directory','completion message'],
          'unchanged_rule':'all training, data, optimizer, augmentation, checkpoint, threshold, and resume logic inherited verbatim',
          'internal_access':False,'external_access':False,'generated':generated}
    out=ROOT/'SWINV2_BASE_MULTI_SEED_EXTENSION_V3_PROTOCOL_LOCK.json'
    out.write_text(json.dumps(lock,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(lock,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
