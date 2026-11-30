from pathlib import Path
import re, json, hashlib, py_compile

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'run_swinv2_base_direct_s42_b16w2_v1.py'
SEEDS=[1234,2025]
DIAG=ROOT/'SWINV2_SEED_DECLARATION_DIAGNOSTIC.txt'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def one_literal(t,old,new,label):
    n=t.count(old)
    if n!=1:raise RuntimeError(f'{label}: expected exactly one occurrence, got {n}: {old}')
    return t.replace(old,new,1)

def replace_seed(t,seed):
    patterns=[
      ('typed uppercase assignment',r'(?m)^(?P<p>\s*SEED\s*:\s*[^=\n]+?\s*=\s*)42(?P<s>\s*(?:#.*)?)$'),
      ('uppercase assignment',r'(?m)^(?P<p>\s*SEED\s*=\s*)42(?P<s>\s*(?:#.*)?)$'),
      ('double-quoted config key',r'(?P<p>[\"]seed[\"]\s*:\s*)42(?P<s>\s*[,}])'),
      ('single-quoted config key',r"(?P<p>[']seed[']\s*:\s*)42(?P<s>\s*[,}])"),
      ('keyword argument',r'(?P<p>\bseed\s*=\s*)42(?P<s>\s*[,\)])'),
    ]
    hits=[]
    for label,pat in patterns:
        matches=list(re.finditer(pat,t))
        if matches:hits.append((label,pat,matches))
    if not hits:
        lines=[f'{i}: {line}' for i,line in enumerate(t.splitlines(),1) if 'seed' in line.lower() or '42' in line]
        DIAG.write_text('\n'.join(lines),encoding='utf-8')
        raise RuntimeError(f'No supported seed declaration found. Diagnostic written to {DIAG.name}')
    label,pat,matches=hits[0]
    if len(matches)!=1:
        raise RuntimeError(f'{label}: expected exactly one occurrence, got {len(matches)}')
    out,n=re.subn(pat,lambda m:m.group('p')+str(seed)+m.group('s'),t,count=1)
    if n!=1:raise RuntimeError(f'{label}: replacement failed')
    return out,label

def main():
    if not SRC.exists():raise FileNotFoundError(SRC)
    src=SRC.read_text(encoding='utf-8')
    for x in ['SWINV2_BASE_DIRECT_S42_B16W2_V1','outputs_swinv2_base_direct_s42_b16w2_v1']:
        if x not in src:raise RuntimeError(f'Official Seed42 signature missing: {x}')
    generated=[]
    for seed in SEEDS:
        t=one_literal(src,'SWINV2_BASE_DIRECT_S42_B16W2_V1',f'SWINV2_BASE_DIRECT_S{seed}_B16W2_V1','protocol')
        t=one_literal(t,'outputs_swinv2_base_direct_s42_b16w2_v1',f'outputs_swinv2_base_direct_s{seed}_b16w2_v1','output directory')
        t,method=replace_seed(t,seed)
        dst=ROOT/f'run_swinv2_base_direct_s{seed}_b16w2_v1.py'
        dst.write_text(t,encoding='utf-8');py_compile.compile(str(dst),doraise=True)
        generated.append({'seed':seed,'runner':str(dst),'seed_replacement_method':method,'sha256':sha(dst)})
    lock={'protocol':'SWINV2_BASE_MULTI_SEED_EXTENSION_V2','source_runner':str(SRC),'source_sha256':sha(SRC),
          'seeds':[42,1234,2025],'changed_fields':['seed','protocol name','output directory'],
          'unchanged_rule':'all other source text is inherited verbatim from official Seed42 runner',
          'internal_access':False,'external_access':False,'generated':generated}
    (ROOT/'SWINV2_BASE_MULTI_SEED_EXTENSION_V2_PROTOCOL_LOCK.json').write_text(json.dumps(lock,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(lock,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
