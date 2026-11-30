from pathlib import Path
import hashlib, json, py_compile
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'run_convnext_joint_cumulative_ordinal_s42_v1.py'
if not SRC.exists(): raise FileNotFoundError(SRC)
text=SRC.read_text(encoding='utf-8')
repls={
"OUT=ROOT/'outputs_convnext_joint_cumulative_ordinal_s42_v1'":"OUT=ROOT/'outputs_convnext_joint_cumulative_ordinal_s42_b8w2_v2'",
"SEED=42; BATCH=4; WORKERS=4; MAX_EPOCHS=25; PATIENCE=10; WARMUP_EPOCHS=1":"SEED=42; BATCH=8; WORKERS=2; MAX_EPOCHS=25; PATIENCE=10; WARMUP_EPOCHS=1",
"PROTOCOL='CONVNEXT_JOINT_CUMULATIVE_ORDINAL_S42_V1'":"PROTOCOL='CONVNEXT_JOINT_CUMULATIVE_ORDINAL_S42_B8W2_V2'"
}
for old,new in repls.items():
    if old not in text: raise RuntimeError(f'Expected source text not found: {old}')
    text=text.replace(old,new)
out=ROOT/'run_convnext_joint_cumulative_ordinal_s42_b8w2_v2.py'
out.write_text(text,encoding='utf-8'); py_compile.compile(str(out),doraise=True)
protocol={
 'protocol':'CONVNEXT_JOINT_CUMULATIVE_ORDINAL_S42_B8W2_V2',
 'purpose':'One-change full Seed42 comparison against completed B4W4 baseline',
 'physical_batch':8,'workers':2,'seed':42,'input_size':384,'precision':'bfloat16',
 'head_lr':5e-5,'backbone_lr':5e-6,'weight_decay':1e-4,
 'selection_rule':'best Validation Grade>=2 F1','protected_test_access':False,
 'rationale':{
  'batch':'B8 is the throughput/VRAM knee. B12 was only about 1.06% faster in isolated GPU steps while using about 2.58 GB more VRAM.',
  'workers':'At B8, W2 loader throughput was 213.35 images/s versus isolated GPU training throughput 49.40 images/s. W2 therefore supplies more than four times the required rate; W4/W8 consume more CPU processes without an expected end-to-end gain.'},
 'locked_no_changes':['learning rates','loss weights','augmentation','warmup','patience','maximum epochs','threshold selection rule']}
(ROOT/'CONVNEXT_JOINT_CUMULATIVE_ORDINAL_S42_B8W2_PROTOCOL_V2.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
files=[out,ROOT/'CONVNEXT_JOINT_CUMULATIVE_ORDINAL_S42_B8W2_PROTOCOL_V2.json']
(ROOT/'CONVNEXT_JOINT_CUMULATIVE_ORDINAL_S42_B8W2_V2_SHA256.txt').write_text('\n'.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}' for p in files)+'\n',encoding='ascii')
print('BUILD PASS')
print(out)
