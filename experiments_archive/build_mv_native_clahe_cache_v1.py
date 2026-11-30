from pathlib import Path
import argparse, json, hashlib
import pandas as pd
from PIL import Image
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
def proc(row,out):
    dst=out/f"{row.image}.png"
    if dst.exists(): return 'exists'
    p=Path(str(row.original_image_path))
    with Image.open(p) as z: a=np.asarray(z.convert('RGB'))
    b=cv2.cvtColor(a,cv2.COLOR_RGB2LAB); l,aa,bb=cv2.split(b); l=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(l)
    rgb=cv2.cvtColor(cv2.merge((l,aa,bb)),cv2.COLOR_LAB2RGB); Image.fromarray(rgb).save(dst,compress_level=3)
    return 'created'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=8);ap.add_argument('--output',default='mv_native_clahe_cache_v1');a=ap.parse_args()
    out=ROOT/a.output;out.mkdir(exist_ok=True);d=pd.read_csv(MANIFEST); d=d[d.split.astype(str).str.lower().isin(['train','val'])].drop_duplicates('image')
    counts={'created':0,'exists':0,'failed':0}; failures=[]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        fut={ex.submit(proc,r,out):r.image for r in d.itertuples(index=False)}
        for i,f in enumerate(as_completed(fut),1):
            try: counts[f.result()]+=1
            except Exception as e: counts['failed']+=1; failures.append({'image':fut[f],'error':repr(e)})
            if i%1000==0: print(i,counts)
    res={'decision':'PASS' if not failures else 'FAIL','n_expected':len(d),'counts':counts,'output':str(out),'failures':failures[:100]}
    (out/'CACHE_COMPLETE.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
if __name__=='__main__':main()
