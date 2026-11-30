from __future__ import annotations
from pathlib import Path
import csv, hashlib, json, re, traceback

ROOTS = [
    Path(r'C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView'),
    Path(r'C:\Users\User\code\Diabetic_Retinopathy_Ensemble_PatientDefB'),
]
OUT = ROOTS[0] / 'analysis_new3_lineage_validation_input_audit_v1'
OUT.mkdir(parents=True, exist_ok=True)

MODEL_PATTERNS = {
    'maxvit': ['maxvit'],
    'convnext': ['convnext'],
    'swinv2': ['swinv2', 'swin_v2'],
    'densenet121': ['densenet121', 'densenet_121'],
    'efficientnetb2': ['efficientnetb2', 'efficientnet_b2', 'effb2'],
    'efficientnetb3': ['efficientnetb3', 'efficientnet_b3', 'effb3'],
    'mobilenetv3': ['mobilenetv3', 'mobilenet_v3'],
    'original3': ['original3', 'original_3'],
}

VALID_EXT = {'.csv', '.npz', '.json'}
SKIP_DIR = {'__pycache__', '.git', 'node_modules', 'checkpoints', 'pretrained'}

def sha256(path: Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''):h.update(b)
    return h.hexdigest()

def detect_model(text: str):
    s=text.lower().replace('-', '_')
    hits=[]
    for model, pats in MODEL_PATTERNS.items():
        if any(p in s for p in pats): hits.append(model)
    return hits

def split_role(text: str):
    s=text.lower()
    if any(k in s for k in ['internal_test','internal-test','locked_internal','internal\\','internal/']):return 'INTERNAL_PROTECTED'
    if any(k in s for k in ['external','holdout']):return 'EXTERNAL_PROTECTED'
    if any(k in s for k in ['validation','_val','val_','oof_val','val.npz']):return 'VALIDATION'
    return 'UNKNOWN'

def csv_header(path: Path):
    try:
        with path.open('r',encoding='utf-8-sig',newline='') as f:return next(csv.reader(f))
    except Exception:return []

def json_summary(path: Path):
    try:
        x=json.loads(path.read_text(encoding='utf-8'))
        if isinstance(x,dict):
            return {'keys':list(x)[:40], 'decision':x.get('decision'), 'protocol':x.get('protocol'), 'threshold':x.get('threshold') or (x.get('best') or {}).get('threshold')}
    except Exception: pass
    return {}

def main():
    report={'protocol':'NEW3_LINEAGE_AND_VALIDATION_INPUT_AUDIT_V1','decision':'REVIEW_REQUIRED','rules':{'internal_content_read':False,'external_content_read':False,'validation_content_header_only':True},'roots':[],'files':[],'model_summary':{},'blockers':[]}
    try:
        for root in ROOTS:
            report['roots'].append({'path':str(root),'exists':root.exists()})
            if not root.exists():continue
            for p in root.rglob('*'):
                if not p.is_file() or p.suffix.lower() not in VALID_EXT:continue
                if any(part.lower() in SKIP_DIR for part in p.parts):continue
                rel=str(p.relative_to(root)); models=detect_model(rel); role=split_role(rel)
                if not models and role=='UNKNOWN':continue
                item={'root':str(root),'relative_path':rel,'absolute_path':str(p),'extension':p.suffix.lower(),'size_bytes':p.stat().st_size,'models':models,'split_role':role,'sha256':sha256(p)}
                if role=='VALIDATION':
                    if p.suffix.lower()=='.csv': item['columns']=csv_header(p)
                    elif p.suffix.lower()=='.json': item['json_summary']=json_summary(p)
                    # NPZ arrays are deliberately not opened in this inventory stage.
                report['files'].append(item)
        for model in MODEL_PATTERNS:
            fs=[f for f in report['files'] if model in f['models']]
            report['model_summary'][model]={'validation':[f['absolute_path'] for f in fs if f['split_role']=='VALIDATION'],'internal_protected':[f['absolute_path'] for f in fs if f['split_role']=='INTERNAL_PROTECTED'],'unknown':[f['absolute_path'] for f in fs if f['split_role']=='UNKNOWN']}
        required=['maxvit','convnext','swinv2','densenet121']
        for model in required:
            if not report['model_summary'][model]['validation']:report['blockers'].append(f'No Validation candidate discovered for {model}')
        report['decision']='PASS_TO_MANUAL_LINEAGE_LOCK' if not report['blockers'] else 'REVIEW_INPUT_PATHS_BEFORE_LOCK'
    except Exception as e:
        report['decision']='FAIL';report['fatal_error']=repr(e);report['traceback']=traceback.format_exc()
    out=OUT/'NEW3_LINEAGE_AND_VALIDATION_INPUT_AUDIT.json';out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False));print('OUTPUT=',out)
if __name__=='__main__':main()
