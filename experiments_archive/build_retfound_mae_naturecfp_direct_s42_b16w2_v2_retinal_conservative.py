from pathlib import Path
import re, hashlib, py_compile, json, sys

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'run_retfound_mae_naturecfp_direct_s42_b16w2_v1.py'
DST=ROOT/'run_retfound_mae_naturecfp_direct_s42_b16w2_v2_retinal_conservative.py'
EXPECTED_SHA='ab5a4b28f08d21039466e15d34ea29f86e940609e5dd933004c3afed656dcabc'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
if not SRC.exists(): raise FileNotFoundError(SRC)
actual=sha(SRC)
if actual!=EXPECTED_SHA:
    raise RuntimeError(f'V1 runner SHA mismatch. expected={EXPECTED_SHA} actual={actual}. Refusing unsafe patch.')
s=SRC.read_text(encoding='utf-8')
orig=s
# Identity/output lock
pairs=[
 ('RETFOUND_MAE_NATURECFP_DIRECT_S42_B16W2_V1','RETFOUND_MAE_NATURECFP_DIRECT_S42_B16W2_V2_RETINAL_CONSERVATIVE'),
 ('outputs_retfound_mae_naturecfp_direct_s42_b16w2_v1','outputs_retfound_mae_naturecfp_direct_s42_b16w2_v2_retinal_conservative'),
 ('RandomResizedCrop224 + HFlip + RandAugment(2,9) + RandomErasing0.25','MildRandomResizedCrop224(scale=0.95-1.0,ratio=0.95-1.05) + HFlip + MildColorJitter; no RandAugment; no RandomErasing'),
]
for a,b in pairs:
    if a not in s: raise RuntimeError(f'Expected identity token not found: {a}')
    s=s.replace(a,b)
# Mild crop: replace scale and ratio in the RRC call while preserving interpolation.
rrc_patterns=[
 (r'(RandomResizedCrop\(INPUT\s*,\s*scale\s*=\s*)\(0\.8\s*,\s*1\.0\)([^\)]*\))',r'\1(0.95,1.0),ratio=(0.95,1.05)\2'),
 (r'(RandomResizedCrop\(INPUT\s*,\s*scale\s*=\s*)\[0\.8\s*,\s*1\.0\]([^\)]*\))',r'\1(0.95,1.0),ratio=(0.95,1.05)\2'),
 (r'(RandomResizedCrop\(\s*224\s*,\s*scale\s*=\s*)\(0\.8\s*,\s*1\.0\)([^\)]*\))',r'\1(0.95,1.0),ratio=(0.95,1.05)\2'),
]
rrc_n=0
for pat,rep in rrc_patterns:
    s,n=re.subn(pat,rep,s,count=1); rrc_n+=n
    if n: break
if rrc_n!=1: raise RuntimeError(f'Failed to patch exactly one RandomResizedCrop (count={rrc_n})')
# Remove RandAugment and RandomErasing transform entries. Require exactly one each.
def remove_transform(text,name):
    pats=[
      rf'^\s*(?:T\.|transforms\.)?{name}\([^\n]*\),?\s*\n',
      rf'^\s*(?:T\.|transforms\.)?{name}\([^\n]*\)\s*\n',
    ]
    total=0
    for pat in pats:
      text,n=re.subn(pat,'',text,flags=re.M); total+=n
    return text,total
s,n_ra=remove_transform(s,'RandAugment')
s,n_re=remove_transform(s,'RandomErasing')
if n_ra!=1 or n_re!=1:
    raise RuntimeError(f'Expected one RandAugment and one RandomErasing entry; got RandAugment={n_ra}, RandomErasing={n_re}')
# Add mild ColorJitter after horizontal flip, preserving alias (T or transforms).
flip_match=re.search(r'^(\s*)((?:T\.|transforms\.)RandomHorizontalFlip\([^\n]*\),?)\s*$',s,flags=re.M)
if not flip_match: raise RuntimeError('RandomHorizontalFlip transform line not found')
indent,line=flip_match.group(1),flip_match.group(2)
alias='T.' if 'T.' in line else 'transforms.'
insert=line+'\n'+indent+alias+'ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05, hue=0.0),'
s=s[:flip_match.start(2)]+insert+s[flip_match.end(2):]
# Protocol assertions
for forbidden in ['RandAugment(', 'RandomErasing(']:
    if forbidden in s: raise RuntimeError(f'Forbidden transform remains: {forbidden}')
for must in ['ColorJitter(', '(0.95,1.0)', 'LABEL_SMOOTHING=0.1', 'BATCH=16', 'WORKERS=2']:
    if must not in s: raise RuntimeError(f'Locked token missing after patch: {must}')
DST.write_text(s,encoding='utf-8')
py_compile.compile(str(DST),doraise=True)
lock={
 'protocol':'RETFOUND_MAE_NATURECFP_DIRECT_S42_B16W2_V2_RETINAL_CONSERVATIVE',
 'source_runner':str(SRC),'source_sha256':actual,'generated_runner':str(DST),'generated_sha256':sha(DST),
 'one_change_family':'augmentation_only',
 'changes':['RandomResizedCrop scale 0.8-1.0 to 0.95-1.0 with ratio 0.95-1.05','remove RandAugment(2,9)','remove RandomErasing(0.25)','add mild ColorJitter brightness=0.10 contrast=0.10 saturation=0.05'],
 'locked_unchanged':['seed42','B16W2','input224','BF16','AdamW','base_lr_5e-3','actual_lr_3.125e-4','weight_decay_0.05','layer_decay_0.65','warmup10','max_epochs50','patience10','drop_path0.2','label_smoothing0.1','threshold policy','train+validation only'],
 'protected_internal_access':False,'protected_external_access':False,
}
(ROOT/'RETFOUND_MAE_NATURECFP_DIRECT_S42_B16W2_V2_RETINAL_CONSERVATIVE_PROTOCOL_LOCK.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
print(json.dumps(lock,indent=2)); print('BUILT=',DST)
