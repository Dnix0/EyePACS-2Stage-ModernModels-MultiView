from __future__ import annotations
from pathlib import Path
import json, hashlib, random, time, traceback, multiprocessing as mp
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import timm
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
OUT=ROOT/'evaluation_maxvit_base384_3seed_meanprob_locked_internal_v1'; OUT.mkdir(exist_ok=True)
MODEL='maxvit_base_tf_384.in21k_ft_in1k'
SEEDS=[42,1234,2025]
RUN_DIRS={s:ROOT/f'outputs_maxvit_base384_direct_s{s}_b8w4_v1' for s in SEEDS}
THRESHOLD=0.4975006282329559
BATCH=8; WORKERS=4; INPUT=384

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def pick(df,names,required=True):
    for c in names:
        if c in df.columns:return c
    if required: raise KeyError(names)
    return None

def norm_eye(x):
    s=str(x).strip().lower()
    return {'l':'left','os':'left','left':'left','r':'right','od':'right','right':'right'}.get(s,s)

class DS(Dataset):
    def __init__(self,df,tf):self.df=df.reset_index(drop=True);self.tf=tf
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        x=self.tf(Image.open(r['_path']).convert('RGB'))
        return x,i

def metrics(y,p,t):
    q=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
    return {'n':len(y),'threshold':t,'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,
            'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'auroc':float(roc_auc_score(y,p)),
            'brier':float(brier_score_loss(y,p)),'nll':float(log_loss(y,p,labels=[0,1])),
            'tn':tn,'fp':fp,'fn':fn,'tp':tp}

def ece(y,p,b=15):
    ed=np.linspace(0,1,b+1);v=0.0
    for i in range(b):
        m=(p>=ed[i])&(p<(ed[i+1]) if i<b-1 else p<=ed[i+1])
        if m.any():v+=m.mean()*abs(y[m].mean()-p[m].mean())
    return float(v)

def worker_init(w):
    s=1000+w;random.seed(s);np.random.seed(s);torch.manual_seed(s)

def load_state(path):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    return ck['model'] if isinstance(ck,dict) and 'model' in ck else ck

def main():
    report={'protocol':'MAXVIT_BASE384_3SEED_MEANPROB_LOCKED_INTERNAL_V1','decision':'FAIL',
            'threshold_source':'locked 3-seed mean-probability Validation','locked_threshold':THRESHOLD,
            'internal_threshold_search':False,'external_access':False}
    try:
        if not MANIFEST.exists():raise FileNotFoundError(MANIFEST)
        ckpts={s:RUN_DIRS[s]/'best_f1.pth' for s in SEEDS}
        for s,p in ckpts.items():
            if not p.exists():raise FileNotFoundError(f'seed{s}: {p}')
        m=pd.read_csv(MANIFEST)
        if 'manifest_row' not in m.columns:m=m.reset_index(names='manifest_row')
        split=pick(m,['split','data_split']); pathc=pick(m,['image_path','cached_path','path'])
        yc=pick(m,['direct_target_geq2','label_geq2','target_geq2','y_true']); grade=pick(m,['dr_grade','grade'])
        pat=pick(m,['patient_id']); eye=pick(m,['eye']); image=pick(m,['image_name'],False)
        d=m[m[split].astype(str).str.lower().isin({'internal','internal_test','test_internal'})].copy()
        if len(d)!=3514:raise RuntimeError(f'Expected Internal n=3514, got {len(d)}')
        d['_path']=d[pathc].astype(str);d['_y']=d[yc].astype(int);d['_eye']=d[eye].map(norm_eye)
        if image is None:d['_image']=d['_path'].map(lambda x:Path(x).name)
        else:d['_image']=d[image].astype(str)
        tf=T.Compose([T.Resize((384,384),interpolation=T.InterpolationMode.BICUBIC),T.ToTensor(),T.Normalize((.5,.5,.5),(.5,.5,.5))])
        ld=DataLoader(DS(d,tf),batch_size=BATCH,shuffle=False,num_workers=WORKERS,pin_memory=True,
                      persistent_workers=True,prefetch_factor=2,worker_init_fn=worker_init)
        probs={};t0=time.time()
        for s in SEEDS:
            model=timm.create_model(MODEL,pretrained=False,num_classes=1,drop_path_rate=.2).cuda().eval()
            model.load_state_dict(load_state(ckpts[s]),strict=True)
            p=np.empty(len(d),dtype=np.float64)
            with torch.no_grad():
                for x,idx in ld:
                    with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x.cuda(non_blocking=True))
                    p[idx.numpy()]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
            probs[s]=p
            del model;torch.cuda.empty_cache()
        meanp=np.mean(np.stack([probs[s] for s in SEEDS],axis=1),axis=1)
        y=d['_y'].to_numpy(int);pred=(meanp>=THRESHOLD).astype(int)
        out=pd.DataFrame({'manifest_row':d['manifest_row'].to_numpy(),'patient_id':d[pat].to_numpy(),'eye':d['_eye'].to_numpy(),
                          'dr_grade':d[grade].to_numpy(),'image_name':d['_image'].to_numpy(),'image_path':d['_path'].to_numpy(),
                          'y_true':y,**{f'probability_seed{s}':probs[s] for s in SEEDS},'probability_mean':meanp,'prediction_mean':pred})
        pred_path=OUT/'MAXVIT_BASE384_3SEED_MEANPROB_INTERNAL_LOCKED.csv'
        out.to_csv(pred_path,index=False,float_format='%.17g')
        img=metrics(y,meanp,THRESHOLD);img['ece15']=ece(y,meanp)
        gs=[]
        for g,z in out.groupby('dr_grade'):
            gs.append({'grade':int(g),'n':len(z),'predicted_positive':int(z.prediction_mean.sum()),
                       'positive_rate_or_recall':float(z.prediction_mean.mean()),
                       'fn':int(len(z)-z.prediction_mean.sum()) if int(g)>=2 else None})
        pt=out.groupby('patient_id').agg(y_true=('y_true','max'),probability=('probability_mean','max'))
        pmet=metrics(pt.y_true.to_numpy(int),pt.probability.to_numpy(float),THRESHOLD)
        typ=out.groupby('patient_id').agg(positive_eyes=('y_true','sum'),probability=('probability_mean','max'))
        sub={}
        for k,n in [(1,'unilateral_positive'),(2,'bilateral_positive')]:
            z=typ[typ.positive_eyes==k];q=z.probability.to_numpy()>=THRESHOLD
            sub[n]={'n':len(z),'recall':float(q.mean()),'fn':int((~q).sum())}
        report.update(decision='PASS_LOCKED_INTERNAL_COMPLETE',seeds=SEEDS,model=MODEL,input_size=INPUT,
                      manifest_sha256=sha(MANIFEST),checkpoint_sha256={str(s):sha(ckpts[s]) for s in SEEDS},
                      prediction_sha256=sha(pred_path),runtime_seconds=time.time()-t0,image_level=img,
                      grade_summary=gs,patient_max=pmet,patient_subgroups=sub,
                      seed_probability_correlation=np.corrcoef(np.stack([probs[s] for s in SEEDS])).tolist())
    except Exception as e:
        report['fatal_error']=repr(e);report['traceback']=traceback.format_exc()
    (OUT/'MAXVIT_BASE384_3SEED_MEANPROB_INTERNAL_LOCKED_METRICS.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':
    mp.freeze_support();main()
