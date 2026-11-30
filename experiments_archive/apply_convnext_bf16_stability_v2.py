from pathlib import Path
import shutil,datetime,py_compile
root=Path(__file__).resolve().parent;dst=root/'src'/'eyepacs2stage'/'trainer.py';src=root/'trainer_modern5_stable_v2.py'
if not dst.exists() or not src.exists():raise FileNotFoundError((dst,src))
stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S');shutil.copy2(dst,dst.with_name(f'trainer.py.before_bf16_v2_{stamp}.bak'));shutil.copy2(src,dst);py_compile.compile(str(dst),doraise=True)
run=root/'outputs_modern5_direct_s42_v1'/'convnextv2_base_direct_S42'
if run.exists():
 quarantine=root/'outputs_modern5_direct_s42_v1'/f'convnextv2_base_direct_S42_FP16_UNSTABLE_{stamp}';run.rename(quarantine);print('QUARANTINED',quarantine)
print('PATCH PASS',dst)
