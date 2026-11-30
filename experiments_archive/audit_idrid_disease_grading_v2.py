from pathlib import Path
import hashlib, json
import pandas as pd

ROOT=Path(r'D:\IDRiD_download')
BROOT=ROOT/'B. Disease Grading'/'B. Disease Grading'
OUT=Path.cwd(); EXTS={'.jpg','.jpeg','.png','.tif','.tiff','.bmp'}
TRAIN_LABEL=BROOT/'2. Groundtruths'/'a. IDRiD_Disease Grading_Training Labels.csv'
TEST_LABEL=BROOT/'2. Groundtruths'/'b. IDRiD_Disease Grading_Testing Labels.csv'
TRAIN_IMG=BROOT/'1. Original Images'/'a. Training Set'
TEST_IMG=BROOT/'1. Original Images'/'b. Testing Set'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def image_map(root):
 xs=[p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTS]
 stems=[p.stem.lower() for p in xs]
 if len(stems)!=len(set(stems)): raise RuntimeError(f'duplicate stems inside {root}')
 return {p.stem.lower():p for p in xs}

for p in [ROOT,BROOT,TRAIN_LABEL,TEST_LABEL,TRAIN_IMG,TEST_IMG]:
 if not p.exists():raise FileNotFoundError(p)

rows=[];report=['IDRiD DISEASE GRADING V2 SPLIT-AWARE AUDIT','='*90]
for split,label_path,img_root in [('train',TRAIN_LABEL,TRAIN_IMG),('test',TEST_LABEL,TEST_IMG)]:
 d=pd.read_csv(label_path);d.columns=d.columns.str.strip(); im=image_map(img_root)
 image_col='Image name'; grade_col='Retinopathy grade'
 d[image_col]=d[image_col].astype(str).str.strip(); d['_stem']=d[image_col].map(lambda x:Path(x).stem.lower())
 label_stems=set(d._stem); image_stems=set(im)
 report += [f'SPLIT={split}',f'LABEL={label_path}',f'LABEL_SHA256={sha(label_path)}',f'IMAGE_ROOT={img_root}',f'LABEL_ROWS={len(d)}',f'IMAGE_FILES={len(im)}',f'LABEL_DUPLICATE_STEMS={d._stem.duplicated().sum()}',f'LABEL_NOT_IN_IMAGES={len(label_stems-image_stems)}',f'IMAGES_NOT_IN_LABEL={len(image_stems-label_stems)}','GRADE_COUNTS',d[grade_col].value_counts().sort_index().to_string(),'']
 for _,r in d.iterrows():
  g=int(r[grade_col]);p=im.get(r._stem)
  rows.append({'dataset':'IDRiD','official_split':split,'image_id':r[image_col],'image_stem':r._stem,'image_path':str(p) if p else '', 'dr_grade':g,'direct_target_geq2':int(g>=2),'stage1_target_geq1':int(g>=1),'stage2_eligible':int(g>=1),'stage2_target_geq2':int(g>=2),'image_found':p is not None,'label_source':str(label_path)})

m=pd.DataFrame(rows);m['_split_key']=m.official_split+'::'+m.image_stem
report += [f'COMBINED_ROWS={len(m)}',f'UNIQUE_SPLIT_KEYS={m._split_key.nunique()}',f'DUPLICATE_SPLIT_KEYS={m._split_key.duplicated().sum()}',f'MISSING_IMAGE_PATHS={(~m.image_found).sum()}','SPLIT_COUNTS',m.official_split.value_counts().to_string(),'COMBINED_GRADE_COUNTS',m.dr_grade.value_counts().sort_index().to_string(),'DIRECT_COUNTS',m.direct_target_geq2.value_counts().sort_index().to_string()]
# Primary official test and supplementary full cohort. No patient-level aggregation: patient IDs unavailable.
test=m[m.official_split.eq('test')].drop(columns=['_split_key']).copy(); full=m.drop(columns=['_split_key']).copy()
status='PASS' if len(test)==103 and len(full)==516 and m._split_key.nunique()==516 and m.image_found.all() else 'REVIEW'
report += ['',f'DECISION={status}',f'PRIMARY_TEST_N={len(test)}',f'PRIMARY_TEST_POS={int(test.direct_target_geq2.sum())}',f'PRIMARY_TEST_NEG={int((1-test.direct_target_geq2).sum())}',f'SUPPLEMENTARY_FULL_N={len(full)}',f'SUPPLEMENTARY_FULL_POS={int(full.direct_target_geq2.sum())}',f'SUPPLEMENTARY_FULL_NEG={int((1-full.direct_target_geq2).sum())}']
(OUT/'idrid_disease_grading_audit_v2.txt').write_text('\n'.join(map(str,report)),encoding='utf-8')
test.to_csv(OUT/'IDRID_OFFICIAL_TEST_MANIFEST.csv',index=False,encoding='utf-8-sig')
full.to_csv(OUT/'IDRID_FULL_LABELED_MANIFEST_SUPPLEMENTARY.csv',index=False,encoding='utf-8-sig')
summary={'decision':status,'root':str(ROOT),'b_root':str(BROOT),'primary_test':{'n':len(test),'positive':int(test.direct_target_geq2.sum()),'negative':int((1-test.direct_target_geq2).sum()),'grade_counts':{str(k):int(v) for k,v in test.dr_grade.value_counts().sort_index().items()}},'supplementary_full':{'n':len(full),'positive':int(full.direct_target_geq2.sum()),'negative':int((1-full.direct_target_geq2).sum()),'grade_counts':{str(k):int(v) for k,v in full.dr_grade.value_counts().sort_index().items()}},'patient_level_available':False,'reason':'No patient identifier or eye-pair mapping is provided in the grading labels; image-level evaluation only unless an independently verified mapping is available.'}
(OUT/'IDRID_DISEASE_GRADING_V2_SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('[%s] IDRiD V2 split-aware audit'%status)
print('PRIMARY_TEST_N',len(test),'POS',int(test.direct_target_geq2.sum()),'NEG',int((1-test.direct_target_geq2).sum()))
