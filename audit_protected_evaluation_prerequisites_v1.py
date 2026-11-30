from pathlib import Path
import json, hashlib

ROOT=Path(__file__).resolve().parent
LOCK=ROOT/'locked_proposed_equal_50_50_validation_v1'/'PROPOSED_EQUAL_50_50_VALIDATION_LOCK.json'
OUT=ROOT/'analysis_proposed_protected_evaluation_preflight_v1'
OUT.mkdir(exist_ok=True)

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

if not LOCK.exists(): raise FileNotFoundError(f'Missing lock: {LOCK}')
lock=json.loads(LOCK.read_text(encoding='utf-8'))
expected={'stage1':0.4220639541745186,'stage2':0.4869550143678982,'soft_product':0.4382280641240555}
if lock.get('decision')!='LOCKED_FOR_PROTECTED_EVALUATION': raise RuntimeError('Lock decision mismatch')
for k,v in expected.items():
 if abs(float(lock['thresholds'][k])-v)>1e-12: raise RuntimeError(f'Threshold mismatch {k}')

# Inventory only. Do not read protected images or labels.
patterns=['*internal*','*holdout*','*independent*','*protected*','*cache*manifest*','*prediction*','*evaluate*locked*.py','*infer*locked*.py']
cands=set()
for pat in patterns:
 for p in ROOT.rglob(pat):
  if OUT in p.parents or '.git' in p.parts: continue
  cands.add(p)
rows=[]
for p in sorted(cands,key=lambda x:str(x).lower()):
 try:
  stat=p.stat()
  rows.append({'path':str(p.relative_to(ROOT)),'type':'dir' if p.is_dir() else 'file','size':stat.st_size if p.is_file() else None,'suffix':p.suffix.lower(),'sha256':sha(p) if p.is_file() and stat.st_size<50_000_000 else None})
 except Exception as e:
  rows.append({'path':str(p),'error':repr(e)})

script_hits=[]
terms=['internal','holdout','independent','cache_root','d:\\','stage1','stage2','maxvit','swinv2','multiview','multi_view']
for p in ROOT.glob('*.py'):
 try:
  t=p.read_text(encoding='utf-8',errors='ignore').lower()
  hits=[z for z in terms if z in t]
  if ('internal' in hits or 'holdout' in hits or 'independent' in hits) and ('stage1' in hits and 'stage2' in hits):
   script_hits.append({'path':p.name,'hits':hits,'sha256':sha(p)})
 except Exception: pass

report={
 'decision':'PREFLIGHT_INVENTORY_ONLY',
 'protected_data_opened':False,
 'lock_file':str(LOCK.relative_to(ROOT)),
 'lock_sha256':sha(LOCK),
 'locked_configuration':lock['configuration'],
 'locked_thresholds':lock['thresholds'],
 'candidate_count':len(rows),
 'candidate_items':rows,
 'candidate_scripts':script_hits,
 'required_before_execution':[
  'Identify official MaxViT SV Stage1/Stage2 3-seed protected prediction or checkpoint lineage',
  'Identify official SwinV2 MV Stage1/Stage2 3-seed protected prediction or checkpoint lineage',
  'Confirm patient-level split and zero overlap with training/validation',
  'Confirm D-drive CACHE_ROOT for all SwinV2 MV 5-view protected caches',
  'Confirm equal 50:50 formula and all locked thresholds are hard-coded/read from lock JSON',
  'Confirm no protected-label threshold/weight/checkpoint selection code path',
  'Run Internal test first, then independent holdout without changing configuration'
 ]
}
(OUT/'PROTECTED_EVALUATION_PREFLIGHT_INVENTORY.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
with open(OUT/'PROTECTED_EVALUATION_CANDIDATES.txt','w',encoding='utf-8') as f:
 for x in rows:f.write(x.get('path',str(x))+'\n')
print(json.dumps({'decision':report['decision'],'protected_data_opened':False,'candidate_count':len(rows),'candidate_scripts':script_hits,'output':str(OUT.resolve())},ensure_ascii=False,indent=2))
