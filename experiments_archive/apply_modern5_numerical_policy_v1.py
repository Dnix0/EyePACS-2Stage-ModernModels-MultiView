from pathlib import Path
import shutil, re, sys
root=Path(__file__).resolve().parent
trainer=root/'src'/'eyepacs2stage'/'trainer.py'
runner=root/'scripts'/'train'/'run_baseline.py'
for p in [trainer,runner]:
    if not p.exists(): raise FileNotFoundError(p)
    bak=p.with_suffix(p.suffix+'.before_modern5_numerical_v1.bak')
    if not bak.exists(): shutil.copy2(p,bak)
# Lower initial AMP scale in the shared trainer.
t=trainer.read_text(encoding='utf-8')
patterns=[
 (r"torch\.amp\.GradScaler\(\s*['\"]cuda['\"]\s*,\s*enabled\s*=\s*([^\)]+)\)", r"torch.amp.GradScaler('cuda', enabled=\1, init_scale=32768.0)"),
 (r"torch\.cuda\.amp\.GradScaler\(\s*enabled\s*=\s*([^\)]+)\)", r"torch.cuda.amp.GradScaler(enabled=\1, init_scale=32768.0)"),
]
orig=t
for pat,repl in patterns:
    t,n=re.subn(pat,repl,t,count=1)
    if n: break
if t==orig and 'init_scale=32768.0' not in t:
    raise RuntimeError('GradScaler constructor pattern not found; no files changed')
trainer.write_text(t,encoding='utf-8')
# Force math SDP only for DeiT III and MaxViT, before model construction.
r=runner.read_text(encoding='utf-8')
marker='# MODERN5_NUMERICAL_POLICY_V1'
block="""\n    # MODERN5_NUMERICAL_POLICY_V1\n    # Avoid non-deterministic memory-efficient attention for the two affected families.\n    if args.model in {'deit3_base_384', 'maxvit_tiny_384'} and torch.cuda.is_available():\n        torch.backends.cuda.enable_flash_sdp(False)\n        torch.backends.cuda.enable_mem_efficient_sdp(False)\n        torch.backends.cuda.enable_math_sdp(True)\n"""
if marker not in r:
    anchor='args=p.parse_args(); set_global_seed(args.seed)'
    if anchor not in r: raise RuntimeError('Runner anchor not found; trainer backup is available')
    r=r.replace(anchor,anchor+block,1)
runner.write_text(r,encoding='utf-8')
print('PATCH PASS')
print(trainer)
print(runner)
