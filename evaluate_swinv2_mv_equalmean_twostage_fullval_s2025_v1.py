from __future__ import annotations
from pathlib import Path
import importlib.util, json, math, hashlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
RUNNER=ROOT/'run_swinv2_mv_equalmean_twostage_s42_v1.py'
MANIFEST=ROOT/'data'/'manifests'/'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
S1_DIR=ROOT/'outputs_swinv2_mv_equalmean_twostage_s2025_v1_stage1_b4w4a4_batched'
S2_DIR=ROOT/'outputs_swinv2_mv_equalmean_twostage_s2025_v1_stage2_b4w4a4_batched'
DIRECT_DIR=ROOT/'__NO_DIRECT_FOR_S2025_FULLVAL__'
OUT=ROOT/'outputs_swinv2_mv_equalmean_twostage_s2025_validation_analysis_v1'
BATCH=4; WORKERS=0; AMP='bf16'; CACHE=Path(r'D:\EyePACS_CACHE\mv_native_clahe_cache_v1')

def load_module():
    spec=importlib.util.spec_from_file_location('mv_runner',RUNNER); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def exact_threshold(y,p):
    order=np.argsort(-p,kind='mergesort'); ys=y[order]; ps=p[order]; tp=np.cumsum(ys); fp=np.cumsum(1-ys); pos=ys.sum(); fn=pos-tp
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp,dtype=float),where=(2*tp+fp+fn)>0); rec=np.divide(tp,pos,out=np.zeros_like(tp,dtype=float),where=pos>0)
    ends=np.r_[ps[1:]!=ps[:-1],True]; idx=np.where(ends)[0]; best=idx[np.lexsort((ps[idx],-rec[idx],-f1[idx]))[0]]; return float(ps[best])
def ece(y,p,bins=15):
    ans=0.; edges=np.linspace(0,1,bins+1)
    for i in range(bins):
        m=(p>=edges[i])&((p<=edges[i+1]) if i==bins-1 else (p<edges[i+1]))
        if m.any(): ans+=m.mean()*abs(y[m].mean()-p[m].mean())
    return float(ans)
def calc(y,p=None,pred=None,t=None,grades=None,patients=None):
    if pred is None: pred=(p>=t).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel()); d={'n':len(y),'threshold':t,'accuracy':(tn+tp)/len(y),'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else 0,'specificity':tn/(tn+fp) if tn+fp else 0,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'tn':tn,'fp':fp,'fn':fn,'tp':tp}
    if p is not None: d.update(auroc=float(roc_auc_score(y,p)),brier=float(brier_score_loss(y,p)),nll=float(log_loss(y,p,labels=[0,1])),ece15=ece(y,p))
    else: d.update(auroc=None,brier=None,nll=None,ece15=None)
    if grades is not None:
        for g in range(5):
            m=grades==g; d[f'grade{g}_n']=int(m.sum()); d[f'grade{g}_positive_rate']=float(pred[m].mean()) if m.any() else None
            if g>=2:d[f'grade{g}_recall']=d[f'grade{g}_positive_rate']
    if patients is not None:
        z=pd.DataFrame({'patient':patients,'y':y,'score':p if p is not None else pred,'pred':pred}).groupby('patient').agg(y=('y','max'),score=('score','max'),pred=('pred','max'))
        pp=(z.score.to_numpy()>=t).astype(int) if p is not None else z.pred.to_numpy().astype(int); py=z.y.to_numpy().astype(int); c=confusion_matrix(py,pp,labels=[0,1]).ravel(); ptn,pfp,pfn,ptp=map(int,c)
        d.update(patient_n=len(z),patient_recall=ptp/(ptp+pfn) if ptp+pfn else 0,patient_specificity=ptn/(ptn+pfp) if ptn+pfp else 0,patient_f1=2*ptp/(2*ptp+pfp+pfn) if 2*ptp+pfp+pfn else 0,patient_fp=pfp,patient_fn=pfn)
    return d

def infer(mod,model,loader,n):
    model.eval(); p=np.empty(n,float)
    with torch.no_grad():
        for x,_,idx in loader:
            x=x.cuda(non_blocking=True)
            with mod.amp_context('cuda',AMP): z,_=model(x)
            p[idx.numpy()]=torch.sigmoid(z.float()).cpu().numpy().reshape(-1)
    return p

def load_model(mod,ckpt):
    model=mod.SwinMVEqualMean('batched').cuda(); ck=torch.load(ckpt,map_location='cpu',weights_only=False); model.load_state_dict(ck['model']); return model,ck

def main():
    OUT.mkdir(exist_ok=True); mod=load_module(); df=pd.read_csv(MANIFEST); va=df[df.split.astype(str).str.lower().isin(['val','valid','validation'])].copy().reset_index(drop=True)
    ds=mod.MultiViewDataset(va,False,'stage1',CACHE); loader=DataLoader(ds,batch_size=BATCH,shuffle=False,num_workers=0,pin_memory=True,persistent_workers=False)
    m1,c1=load_model(mod,S1_DIR/'best_f1.pth'); p1=infer(mod,m1,loader,len(va)); del m1; torch.cuda.empty_cache()
    m2,c2=load_model(mod,S2_DIR/'best_f1.pth'); p2=infer(mod,m2,loader,len(va)); del m2; torch.cuda.empty_cache()
    t1=float(c1['best']['threshold']); t2=float(c2['best']['threshold']); y=va.direct_target_geq2.astype(int).to_numpy(); grades=va.dr_grade.astype(int).to_numpy(); patients=va.patient_id.astype(str).to_numpy()
    hard=((p1>=t1)&(p2>=t2)).astype(int); soft=p1*p2; ts=exact_threshold(y,soft); softpred=(soft>=ts).astype(int)
    rows=[]
    rows.append({'method':'MV EqualMean Hard Cascade',**calc(y,pred=hard,grades=grades,patients=patients)})
    rows.append({'method':'MV EqualMean Soft Product',**calc(y,p=soft,pred=softpred,t=ts,grades=grades,patients=patients)})
    # include direct MV if available
    dpath=DIRECT_DIR/'best_f1_validation_predictions.csv'
    if dpath.exists():
        d=pd.read_csv(dpath); d=d.set_index('image').loc[va.image.astype(str)].reset_index(); pdirect=d.probability.to_numpy(); td=float(json.loads((DIRECT_DIR/'best_f1_metrics.json').read_text())['threshold']); rows.append({'method':'MV EqualMean Direct',**calc(y,p=pdirect,t=td,grades=grades,patients=patients)})
    pd.DataFrame(rows).to_csv(OUT/'MV_EQUALMEAN_DIRECT_HARD_SOFT_VALIDATION_METRICS.csv',index=False)
    out=va[['image','patient_id','eye','dr_grade','direct_target_geq2','stage1_target_geq1','stage2_eligible']].copy(); out['p_stage1']=p1;out['p_stage2_fullval']=p2;out['p_soft_product']=soft;out['pred_stage1']=(p1>=t1).astype(int);out['pred_stage2']=(p2>=t2).astype(int);out['pred_hard']=hard;out['pred_soft']=softpred
    if dpath.exists():out['p_direct_mv']=pdirect;out['pred_direct_mv']=(pdirect>=td).astype(int)
    out.to_csv(OUT/'MV_EQUALMEAN_FULLVAL_ALIGNED_PREDICTIONS.csv',index=False,float_format='%.17g')
    ref=y==1; s1drop=ref&(p1<t1); s2fn=ref&(p1>=t1)&(p2<t2)
    routing=[]
    for name,mask in [('referable',ref),('grade2',grades==2),('grade3plus',grades>=3)]:
        routing.append({'subset':name,'n':int(mask.sum()),'stage1_dropout':int((mask&(p1<t1)).sum()),'stage2_fn_after_pass':int((mask&(p1>=t1)&(p2<t2)).sum()),'hard_tp':int((mask&(hard==1)).sum()),'stage1_dropout_share_of_fn':float((mask&(p1<t1)).sum()/max(1,(mask&(hard==0)).sum()))})
    pd.DataFrame(routing).to_csv(OUT/'MV_EQUALMEAN_STAGE_LOSS_DECOMPOSITION.csv',index=False)
    grade=[]
    for g in range(5):
        m=grades==g; grade.append({'grade':g,'n':int(m.sum()),'stage1_pass_rate':float((p1[m]>=t1).mean()),'stage2_positive_rate':float((p2[m]>=t2).mean()),'hard_positive_rate':float(hard[m].mean()),'soft_positive_rate':float(softpred[m].mean())})
    pd.DataFrame(grade).to_csv(OUT/'MV_EQUALMEAN_GRADEWISE_ROUTING.csv',index=False)
    audit={'decision':'PASS','n':len(va),'stage1_threshold':t1,'stage2_threshold':t2,'soft_threshold':ts,'stage1_best_epoch':c1['best']['epoch'],'stage2_best_epoch':c2['best']['epoch'],'internal_access':False,'external_access':False}
    (OUT/'MV_EQUALMEAN_CASCADE_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf-8'); print(json.dumps(audit,indent=2)); print(pd.DataFrame(rows)[['method','f1','recall','specificity','auroc','grade2_recall','patient_recall','patient_fn']].to_string(index=False))
if __name__=='__main__':
    import multiprocessing as mp;mp.freeze_support();main()
