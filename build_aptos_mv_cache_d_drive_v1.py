from pathlib import Path
import argparse, hashlib, json, os, shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from PIL import Image

DEFAULT_MANIFEST='APTOS_LOCKED_EXTERNAL_MANIFEST.csv'
DEFAULT_OUTPUT=r'D:\EyePACS_CACHE\external\aptos_mv_native_clahe_cache_v1'
EXPECTED=3662

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def clahe_rgb(src,dst):
 import cv2
 dst=Path(dst)
 if dst.is_file():
  try:
   with Image.open(dst) as z:z.verify()
   return 'reused'
  except Exception:dst.unlink(missing_ok=True)
 with Image.open(src) as z:a=np.asarray(z.convert('RGB'))
 lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB);l,aa,bb=cv2.split(lab)
 l=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(l)
 out=cv2.cvtColor(cv2.merge((l,aa,bb)),cv2.COLOR_LAB2RGB)
 tmp=dst.with_suffix('.png.tmp')
 Image.fromarray(out).save(tmp,format='PNG',optimize=False)
 tmp.replace(dst)
 return 'computed'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',default=DEFAULT_MANIFEST);ap.add_argument('--output',default=DEFAULT_OUTPUT);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
 manifest=Path(a.manifest).resolve();out=Path(a.output).resolve()
 if os.name=='nt' and out.drive.upper()!='D:':raise RuntimeError(f'CACHE_ROOT must be on D drive: {out}')
 if not manifest.is_file():raise FileNotFoundError(manifest)
 out.mkdir(parents=True,exist_ok=True)
 d=pd.read_csv(manifest);q=d.copy().reset_index(drop=True)
 if 'image_id' not in q.columns:
  for c in ['image','id_code','image_name']:
   if c in q.columns: q=q.rename(columns={c:'image_id'}); break
 required={'image_id','image_path','dr_grade','direct_target_geq2','stage1_target_geq1','stage2_eligible','stage2_target_geq2'}; missing=required-set(q.columns)
 if missing: raise KeyError(f'Manifest columns missing: {sorted(missing)}')
 if len(q)!=EXPECTED or q.image_id.duplicated().any() or q.image_path.duplicated().any():raise RuntimeError('Manifest count/duplicate audit failed')
 missing=[x for x in q.image_path.astype(str) if not Path(x).is_file()]
 if missing:raise FileNotFoundError(f'{len(missing)} source images missing')
 jobs=[(str(r.image_path),str(out/(str(r.image_id)+'.png'))) for _,r in q.iterrows()]
 stats={'computed':0,'reused':0}
 with ProcessPoolExecutor(max_workers=a.workers) as ex:
  fut={ex.submit(clahe_rgb,s,t):(s,t) for s,t in jobs}
  for i,f in enumerate(as_completed(fut),1):
   stats[f.result()]+=1
   if i%100==0 or i==len(fut):print(f'[CACHE] {i}/{len(fut)} computed={stats["computed"]} reused={stats["reused"]}',flush=True)
 files=list(out.glob('*.png'))
 expected_names={str(x)+'.png' for x in q.image_id.astype(str)};actual={x.name for x in files}
 if actual!=expected_names:raise RuntimeError(f'Cache name audit failed missing={len(expected_names-actual)} extra={len(actual-expected_names)}')
 audit={'decision':'PASS','manifest':str(manifest),'manifest_sha256':sha256(manifest),'cache_root':str(out),'drive':out.drive,'expected':EXPECTED,'actual':len(files),'computed':stats['computed'],'reused':stats['reused'],'workers':a.workers}
 (out/'APTOS_MV_CACHE_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
