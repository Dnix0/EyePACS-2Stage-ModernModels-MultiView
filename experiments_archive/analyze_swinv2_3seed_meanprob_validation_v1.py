from __future__ import annotations
from pathlib import Path
import json, hashlib, math
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parent
INPUTS = {
    's42': ROOT/'outputs_swinv2_base_direct_s42_b16w2_v1'/'best_f1_validation_predictions.csv',
    's1234': ROOT/'outputs_swinv2_base_direct_s1234_b16w2_v1'/'best_f1_validation_predictions.csv',
    's2025': ROOT/'outputs_swinv2_base_direct_s2025_b16w2_v1'/'best_f1_validation_predictions.csv',
}
OUT = ROOT/'analysis_swinv2_base_3seed_meanprob_validation_v1'
OUT.mkdir(exist_ok=True)
OUT_CSV = OUT/'SWINV2_BASE_3SEED_MEANPROB_VALIDATION.csv'
OUT_JSON = OUT/'SWINV2_BASE_3SEED_MEANPROB_VALIDATION_ANALYSIS.json'
THRESHOLD_CURVE = OUT/'threshold_curve.csv'

REQUIRED = ['patient_id','eye','dr_grade','y_true','probability']

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def norm_patient(v):
    s=str(v).strip()
    try:
        x=float(s)
        if x.is_integer(): return str(int(x))
    except Exception: pass
    return s

def norm_eye(v):
    s=str(v).strip().lower()
    mp={'l':'left','os':'left','left':'left','r':'right','od':'right','right':'right'}
    return mp.get(s,s)

def load_one(name,path):
    if not path.exists(): raise FileNotFoundError(path)
    d=pd.read_csv(path)
    missing=[c for c in REQUIRED if c not in d.columns]
    if missing: raise RuntimeError(f'{name}: missing columns {missing}')
    if len(d)!=7026: raise RuntimeError(f'{name}: n={len(d)}, expected 7026')
    d=d.copy()
    d['patient_norm']=d['patient_id'].map(norm_patient)
    d['eye_norm']=d['eye'].map(norm_eye)
    d['key']=d['patient_norm']+'|'+d['eye_norm']
    if d['key'].duplicated().any(): raise RuntimeError(f'{name}: duplicate patient+eye keys')
    return d

def metrics(y,p,t):
    q=(p>=t).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,q,labels=[0,1]).ravel())
    return {
      'n':int(len(y)),'threshold':float(t),'accuracy':float((tn+tp)/len(y)),
      'precision':float(tp/(tp+fp)) if tp+fp else 0.0,
      'recall':float(tp/(tp+fn)) if tp+fn else 0.0,
      'specificity':float(tn/(tn+fp)) if tn+fp else 0.0,
      'f1':float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.0,
      'auroc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),
      'nll':float(log_loss(y,p,labels=[0,1])),'tn':tn,'fp':fp,'fn':fn,'tp':tp
    }

def ece(y,p,bins=15):
    edges=np.linspace(0,1,bins+1); total=0.0; rows=[]
    for i in range(bins):
        m=(p>=edges[i]) & ((p<edges[i+1]) if i<bins-1 else (p<=edges[i+1]))
        n=int(m.sum())
        conf=float(p[m].mean()) if n else None
        acc=float(y[m].mean()) if n else None
        if n: total += (n/len(y))*abs(acc-conf)
        rows.append({'bin':i,'lo':float(edges[i]),'hi':float(edges[i+1]),'n':n,'mean_probability':conf,'empirical_positive_rate':acc})
    return float(total), rows

def select_threshold(y,p):
    vals=np.unique(p)
    order=np.argsort(-p); ys=y[order]; ps=p[order]
    tp=np.cumsum(ys==1); fp=np.cumsum(ys==0)
    total_pos=int((y==1).sum()); fn=total_pos-tp
    last=np.r_[ps[:-1]!=ps[1:], True]
    idx=np.where(last)[0]
    thresholds=ps[idx]; tps=tp[idx]; fps=fp[idx]; fns=fn[idx]
    f1=np.divide(2*tps,2*tps+fps+fns,out=np.zeros_like(tps,dtype=float),where=(2*tps+fps+fns)>0)
    rec=np.divide(tps,tps+fns,out=np.zeros_like(tps,dtype=float),where=(tps+fns)>0)
    spec=np.divide((len(y)-total_pos)-fps,(len(y)-total_pos),out=np.zeros_like(fps,dtype=float),where=(len(y)-total_pos)>0)
    curve=pd.DataFrame({'threshold':thresholds,'f1':f1,'recall':rec,'specificity':spec,'tp':tps,'fp':fps,'fn':fns})
    best_f1=float(curve.f1.max())
    c=curve[np.isclose(curve.f1,best_f1,rtol=0,atol=1e-15)]
    best_rec=float(c.recall.max()); c=c[np.isclose(c.recall,best_rec,rtol=0,atol=1e-15)]
    best=c.sort_values('threshold',ascending=True).iloc[0]
    return float(best.threshold), curve.sort_values('threshold')

def main():
    report={'protocol':'SWINV2_BASE_3SEED_MEANPROB_VALIDATION_V1','decision':'FAIL','validation_only':True,'internal_access':False,'external_access':False}
    try:
        ds={k:load_one(k,p) for k,p in INPUTS.items()}
        base=ds['s42'][['key','manifest_row','patient_id','eye','dr_grade','image_name','image_path','y_true']].copy()
        for name in ['s1234','s2025']:
            chk=base[['key','dr_grade','y_true']].merge(ds[name][['key','dr_grade','y_true']],on='key',suffixes=('_base','_'+name),validate='one_to_one')
            if len(chk)!=7026 or not (chk.dr_grade_base.to_numpy()==chk['dr_grade_'+name].to_numpy()).all() or not (chk.y_true_base.to_numpy()==chk['y_true_'+name].to_numpy()).all():
                raise RuntimeError(f'{name}: alignment/label mismatch')
        for name,d in ds.items():
            base=base.merge(d[['key','probability']].rename(columns={'probability':'probability_'+name}),on='key',validate='one_to_one')
        probs=base[['probability_s42','probability_s1234','probability_s2025']].to_numpy(float)
        base['probability_mean']=probs.mean(axis=1)
        y=base.y_true.to_numpy(int); p=base.probability_mean.to_numpy(float)
        threshold,curve=select_threshold(y,p)
        base['prediction_mean']=(p>=threshold).astype(int)
        m=metrics(y,p,threshold); cal,bins=ece(y,p,15); m['ece15']=cal
        base.to_csv(OUT_CSV,index=False,float_format='%.17g')
        curve.to_csv(THRESHOLD_CURVE,index=False,float_format='%.17g')
        pd.DataFrame(bins).to_csv(OUT/'reliability_bins.csv',index=False)
        grades=[]
        for g,s in base.groupby('dr_grade'):
            grades.append({'grade':int(g),'n':int(len(s)),'predicted_positive':int(s.prediction_mean.sum()),'positive_rate_or_recall':float(s.prediction_mean.mean()),'fn':int((1-s.prediction_mean).sum()) if int(g)>=2 else None,'probability_mean':float(s.probability_mean.mean()),'probability_median':float(s.probability_mean.median())})
        pt=base.groupby('patient_id').agg(y_true=('y_true','max'),probability=('probability_mean','max'))
        pm=metrics(pt.y_true.to_numpy(int),pt.probability.to_numpy(float),threshold); pece,_=ece(pt.y_true.to_numpy(int),pt.probability.to_numpy(float),15);pm['ece15']=pece
        sub=base.groupby('patient_id').agg(positive_eyes=('y_true','sum'),probability=('probability_mean','max'))
        subgroups={}
        for k,nm in [(1,'unilateral_positive'),(2,'bilateral_positive')]:
            s=sub[sub.positive_eyes==k]; q=s.probability.to_numpy()>=threshold
            subgroups[nm]={'n':int(len(s)),'recall':float(q.mean()),'fn':int((~q).sum())}
        corr=np.corrcoef(probs,rowvar=False)
        report.update(decision='PASS_TO_SWINV2_3SEED_LOCKED_INTERNAL',alignment_n=int(len(base)),input_sha256={k:sha256(v) for k,v in INPUTS.items()},image_level=m,grade_summary=grades,patient_max=pm,patient_subgroups=subgroups,seed_probability_correlation={'s42_s1234':float(corr[0,1]),'s42_s2025':float(corr[0,2]),'s1234_s2025':float(corr[1,2])},output_csv_sha256=sha256(OUT_CSV),threshold_policy='exact F1 -> recall -> lower threshold')
    except Exception as e:
        import traceback
        report['fatal_error']=repr(e);report['traceback']=traceback.format_exc()
    OUT_JSON.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2));print('OUTPUT=',OUT)
if __name__=='__main__': main()
