from pathlib import Path
import json
import pandas as pd

ROOT = Path(r"D:\IDRiD_download")
OUT = Path.cwd()
IMAGE_EXTS = {'.jpg','.jpeg','.png','.tif','.tiff','.bmp'}

def norm(s):
    return str(s).strip()

def find_col(cols, includes):
    for c in cols:
        x=c.lower().strip()
        if all(k in x for k in includes):
            return c
    return None

if not ROOT.exists():
    raise FileNotFoundError(f'IDRiD root not found: {ROOT}')

all_files=sorted(p for p in ROOT.rglob('*') if p.is_file())
images=[p for p in all_files if p.suffix.lower() in IMAGE_EXTS]
tables=[p for p in all_files if p.suffix.lower() in {'.csv','.xls','.xlsx','.tsv'}]

# Group candidate paths by official A/B/C concepts.
keywords={
    'A_segmentation':['segment'],
    'B_disease_grading':['grading','disease'],
    'C_localization':['localiz'],
}
groups={k:[] for k in keywords}
for p in all_files:
    low=str(p).lower()
    for k,ks in keywords.items():
        if any(x in low for x in ks): groups[k].append(str(p))

report=[]
report += ['IDRiD LOCAL AUDIT','='*90,f'ROOT={ROOT}',f'ROOT_EXISTS={ROOT.exists()}',f'ALL_FILES={len(all_files)}',f'ALL_IMAGES={len(images)}',f'TABLE_FILES={len(tables)}','']
for k,v in groups.items():
    report += [f'{k}_FILES={len(v)}']
report.append('')

# Inspect all table files and identify DR grade tables.
summary={'root':str(ROOT),'all_files':len(all_files),'all_images':len(images),'tables':[],'grading_candidates':[]}
manifest_rows=[]
for p in tables:
    try:
        if p.suffix.lower()=='.csv':
            try: d=pd.read_csv(p)
            except Exception: d=pd.read_csv(p,sep=';')
        elif p.suffix.lower()=='.tsv': d=pd.read_csv(p,sep='\t')
        else: d=pd.read_excel(p)
        d.columns=[str(c).strip() for c in d.columns]
        entry={'path':str(p),'shape':[int(d.shape[0]),int(d.shape[1])],'columns':d.columns.tolist()}
        summary['tables'].append(entry)
        report += [f'TABLE={p}',f'SHAPE={d.shape}',f'COLUMNS={d.columns.tolist()}']
        # Typical IDRiD columns include Image name and Retinopathy grade.
        image_col=find_col(d.columns,['image']) or find_col(d.columns,['id'])
        dr_col=find_col(d.columns,['retinopathy','grade']) or find_col(d.columns,['dr','grade'])
        if dr_col is None:
            for c in d.columns:
                if 'grade' in c.lower() and 'edema' not in c.lower() and 'risk' not in c.lower(): dr_col=c; break
        if image_col and dr_col:
            e=entry|{'image_col':image_col,'dr_col':dr_col,'grade_counts':{str(k):int(v) for k,v in d[dr_col].value_counts(dropna=False).sort_index().items()}}
            summary['grading_candidates'].append(e)
            report += [f'GRADING_CANDIDATE=YES',f'IMAGE_COL={image_col}',f'DR_COL={dr_col}',d[dr_col].value_counts(dropna=False).sort_index().to_string()]
            # Match images by stem; determine split from path.
            image_map={x.stem.lower():x for x in images}
            for _,r in d.iterrows():
                raw=norm(r[image_col]); stem=Path(raw).stem.lower(); ip=image_map.get(stem)
                try: grade=int(float(r[dr_col]))
                except Exception: grade=None
                low=str(p).lower()
                split='test' if 'test' in low else ('train' if 'train' in low else 'unspecified')
                manifest_rows.append({'image_id':raw,'image_stem':stem,'image_path':str(ip) if ip else '', 'dr_grade':grade,'direct_target_geq2':int(grade>=2) if grade is not None else '', 'stage1_target_geq1':int(grade>=1) if grade is not None else '', 'stage2_eligible':int(grade>=1) if grade is not None else '', 'stage2_target_geq2':int(grade>=2) if grade is not None else '', 'official_split':split,'label_source':str(p),'image_found':bool(ip)})
        else:
            report.append('GRADING_CANDIDATE=NO')
        report.append('')
    except Exception as e:
        report += [f'TABLE={p}',f'READ_ERROR={type(e).__name__}: {e}','']

man=pd.DataFrame(manifest_rows)
if len(man):
    # remove duplicate rows from accidentally repeated label tables only after exposing them in audit
    report += ['COMBINED_GRADING_ROWS='+str(len(man)), 'DUPLICATE_IMAGE_STEMS='+str(int(man.image_stem.duplicated().sum())), 'MISSING_IMAGE_MATCHES='+str(int((~man.image_found).sum()))]
    report += ['OFFICIAL_SPLIT_COUNTS',man.official_split.value_counts(dropna=False).to_string(),'GRADE_COUNTS',man.dr_grade.value_counts(dropna=False).sort_index().to_string()]
    man.to_csv(OUT/'IDRID_DISEASE_GRADING_MANIFEST_AUDIT.csv',index=False,encoding='utf-8-sig')

(OUT/'idrid_disease_grading_audit.txt').write_text('\n'.join(report),encoding='utf-8')
(OUT/'IDRID_DISEASE_GRADING_AUDIT_SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
(OUT/'idrid_all_table_paths.txt').write_text('\n'.join(map(str,tables)),encoding='utf-8')
(OUT/'idrid_all_image_directories.txt').write_text('\n'.join(sorted({str(p.parent) for p in images})),encoding='utf-8')
print('[PASS] IDRiD audit completed')
print('OUTPUT=idrid_disease_grading_audit.txt')
print('OUTPUT=IDRID_DISEASE_GRADING_AUDIT_SUMMARY.json')
print('OUTPUT=IDRID_DISEASE_GRADING_MANIFEST_AUDIT.csv')
