from pathlib import Path
import json, hashlib, math, time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss, log_loss, confusion_matrix
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'ensemble2_locked_outputs_20261109'
SEED=20261109
B=5000

FILES={
 'max_val':'MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION.csv',
 'swin_val':'SWINV2_BASE_3SEED_MEANPROB_VALIDATION.csv',
 'max_test':'MAXVIT_internal_test_LOCKED_PREDICTIONS.csv',
 'swin_test':'SWINV2_internal_test_LOCKED_PREDICTIONS.csv',
 'original3':'CANONICAL_ORIGINAL3_INTERNAL_TEST_ROW_PREDICTIONS.csv',
}
OPTIONAL={
 'max_twostage':['MAXVIT_S42_TWOSTAGE_VALIDATION.csv','MAXVIT_S1234_TWOSTAGE_VALIDATION.csv','MAXVIT_S2025_TWOSTAGE_VALIDATION.csv'],
 'swin_twostage':['SWINV2_S42_TWOSTAGE_VALIDATION.csv','SWINV2_S1234_TWOSTAGE_VALIDATION.csv','SWINV2_S2025_TWOSTAGE_VALIDATION.csv'],
}


def holm_adjust(pvals):
 p=np.asarray(pvals,dtype=float)
 m=len(p)
 order=np.argsort(p)
 adj_sorted=np.empty(m,dtype=float)
 running=0.0
 for rank,idx in enumerate(order):
  val=(m-rank)*p[idx]
  running=max(running,val)
  adj_sorted[rank]=min(running,1.0)
 adj=np.empty(m,dtype=float)
 for rank,idx in enumerate(order): adj[idx]=adj_sorted[rank]
 return adj

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def find_file(name):
 cands=[ROOT/name,ROOT/'ensemble2_inputs'/name,ROOT/'statistical_inputs'/name]
 for p in cands:
  if p.exists(): return p
 hits=list(ROOT.rglob(name))
 if len(hits)==1:return hits[0]
 if not hits: raise FileNotFoundError(name)
 raise RuntimeError(f'Ambiguous file {name}: {hits}')

def eye_norm(x):
 s=str(x).strip().lower()
 if s in {'l','left','os','0'}:return 'left'
 if s in {'r','right','od','1'}:return 'right'
 return s

def prep(df):
 d=df.copy()
 # labels
 if 'direct_target_geq2' in d: d['_y']=pd.to_numeric(d.direct_target_geq2).astype(int)
 elif 'y_true' in d: d['_y']=pd.to_numeric(d.y_true).astype(int)
 elif 'y' in d: d['_y']=pd.to_numeric(d.y).astype(int)
 else: raise KeyError('No binary label')
 # grade
 if 'dr_grade' in d:d['_grade']=pd.to_numeric(d.dr_grade)
 else:d['_grade']=np.nan
 # pid/eye/key
 if 'patient_id' in d: pid=d.patient_id.astype(str).str.replace(r'\.0$','',regex=True)
 elif 'patient_id_external' in d: pid=d.patient_id_external.astype(str)
 else: raise KeyError('No patient_id')
 if 'eye_norm' in d: eye=d.eye_norm.map(eye_norm)
 elif 'eye' in d: eye=d.eye.map(eye_norm)
 elif 'image_name' in d: eye=d.image_name.astype(str).str.extract(r'_(left|right)$',expand=False).map(eye_norm)
 elif 'image' in d: eye=d.image.astype(str).str.extract(r'_(left|right)$',expand=False).map(eye_norm)
 else: raise KeyError('No eye')
 d['_pid']=pid;d['_eye']=eye;d['_key']=pid+'_'+eye
 if d._key.duplicated().any():raise RuntimeError('Duplicate keys')
 return d

def probcol(d,names):
 for n in names:
  if n in d:return pd.to_numeric(d[n]).to_numpy(float)
 raise KeyError(f'Missing probability column: {names}')

def f1_threshold(y,p):
 vals=np.unique(p)
 cand=np.r_[0.0,(vals[:-1]+vals[1:])/2,1.0]
 best=None
 for t in cand:
  z=(p>=t).astype(int)
  f=f1_score(y,z,zero_division=0);r=recall_score(y,z,zero_division=0)
  k=(f,r,-t)
  if best is None or k>best[0]:best=(k,float(t))
 return best[1]

def ece(y,p,bins=15):
 edges=np.linspace(0,1,bins+1);v=0
 for i in range(bins):
  m=(p>=edges[i])&(p<(edges[i+1] if i<bins-1 else edges[i+1]+1e-12))
  if m.any():v+=m.mean()*abs(y[m].mean()-p[m].mean())
 return float(v)

def metrics(y,p,t,grade=None):
 z=(p>=t).astype(int);tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel()
 r={'n':len(y),'threshold':t,'accuracy':accuracy_score(y,z),'precision':precision_score(y,z,zero_division=0),'recall':recall_score(y,z,zero_division=0),'specificity':tn/(tn+fp) if tn+fp else np.nan,'f1':f1_score(y,z,zero_division=0),'auroc':roc_auc_score(y,p),'auprc':average_precision_score(y,p),'brier':brier_score_loss(y,p),'nll':log_loss(y,np.c_[1-p,p],labels=[0,1]),'ece15':ece(y,p),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
 if grade is not None:
  m=np.asarray(grade)==2;r['grade2_recall']=float(z[m].mean()) if m.any() else np.nan
 return r

def pmax(d,p):
 q=pd.DataFrame({'pid':d._pid,'y':d._y,'p':p}).groupby('pid',as_index=False).agg(y=('y','max'),p=('p','max'))
 return q

def boot_diff(d,pa,ta,pb,tb,cluster=True):
 rng=np.random.default_rng(SEED);rows=[]
 units=d._pid.unique() if cluster else np.arange(len(d))
 maps={u:np.flatnonzero(d._pid.to_numpy()==u) for u in units} if cluster else None
 y=d._y.to_numpy();g=d._grade.to_numpy()
 base=metrics(y,pa,ta,g);comp=metrics(y,pb,tb,g)
 keys=['accuracy','recall','specificity','f1','auroc','grade2_recall','fn']
 vals={k:[] for k in keys}
 for _ in range(B):
  uu=rng.choice(units,len(units),replace=True)
  idx=np.concatenate([maps[u] for u in uu]) if cluster else uu
  try:
   a=metrics(y[idx],pa[idx],ta,g[idx]);b=metrics(y[idx],pb[idx],tb,g[idx])
  except ValueError:continue
  for k in keys: vals[k].append(b[k]-a[k])
 out=[]
 for k in keys:
  lo,hi=np.quantile(vals[k],[.025,.975]);out.append({'metric':k,'base':base[k],'comparison':comp[k],'difference':comp[k]-base[k],'ci_low':lo,'ci_high':hi})
 return out

def correction(d,pa,ta,pb,tb):
 y=d._y.to_numpy();a=(pa>=ta).astype(int);b=(pb>=tb).astype(int)
 ca=a==y;cb=b==y;c=int((~ca&cb).sum());h=int((ca&~cb).sum())
 p=binomtest(min(c,h),c+h,.5).pvalue if c+h else 1.0
 return {'correction':c,'harm':h,'net':c-h,'mcnemar_raw_p':p}

def align(a,b):
 # Preserve _key after every alignment so that the returned frames can be
 # aligned again with a third source (for example Original-3).
 x=a.set_index('_key',drop=False)
 y=b.set_index('_key',drop=False)
 if set(x.index)!=set(y.index):
  raise RuntimeError(f'Key mismatch {len(set(x.index)-set(y.index))}/{len(set(y.index)-set(x.index))}')
 y=y.loc[x.index]
 if not np.array_equal(x['_y'].to_numpy(),y['_y'].to_numpy()):
  raise RuntimeError('Label mismatch')
 return x.reset_index(drop=True),y.reset_index(drop=True)

def load_twostage(files):
 ds=[prep(pd.read_csv(find_file(f))) for f in files]
 base=ds[0]
 for d in ds[1:]:base,d=align(base,d)
 return ds

def ts_cols(d):
 p1=probcol(d,['p_stage1','stage1_prob','p1','stage1_probability','p_stage1_mean3'])
 p2=probcol(d,['p_stage2','stage2_prob','p2','stage2_probability','p_stage2_mean3'])
 return p1,p2

def main():
 OUT.mkdir(exist_ok=True)
 paths={k:find_file(v) for k,v in FILES.items()}
 maxv=prep(pd.read_csv(paths['max_val'])); swinv=prep(pd.read_csv(paths['swin_val']));maxv,swinv=align(maxv,swinv)
 p_mv=probcol(maxv,['probability_mean','p_direct_mean3']);p_sv=probcol(swinv,['probability_mean','p_direct_mean3']);p_e2v=(p_mv+p_sv)/2;y=maxv._y.to_numpy();g=maxv._grade.to_numpy();t_e2=f1_threshold(y,p_e2v)
 locks={'direct_e2_threshold':t_e2,'weight_maxvit':.5,'weight_swinv2':.5}
 val_rows=[]
 for name,p,t in [('maxvit_direct',p_mv,f1_threshold(y,p_mv)),('swinv2_direct',p_sv,f1_threshold(y,p_sv)),('direct_ensemble2',p_e2v,t_e2)]:
  r=metrics(y,p,t,g);r.update(split='validation',method=name);val_rows.append(r)
 # Two-stage E2 validation if six files exist
 ts_available=True
 try:
  mds=load_twostage(OPTIONAL['max_twostage']);sds=load_twostage(OPTIONAL['swin_twostage'])
  for i in range(3):mds[i],sds[i]=align(mds[i],sds[i])
  p1m=[];p2m=[];p1s=[];p2s=[]
  for d in mds:a,b=ts_cols(d);p1m.append(a);p2m.append(b)
  for d in sds:a,b=ts_cols(d);p1s.append(a);p2s.append(b)
  p1e=(np.mean(p1m,0)+np.mean(p1s,0))/2;p2e=(np.mean(p2m,0)+np.mean(p2s,0))/2
  t1=f1_threshold(y,p1e);eligible=maxv._grade.to_numpy()>=1;t2=f1_threshold(y[eligible],p2e[eligible]);ps=p1e*p2e;ts=f1_threshold(y,ps)
  ph=((p1e>=t1)&(p2e>=t2)).astype(float)
  locks.update({'stage1_e2_threshold':t1,'stage2_e2_threshold':t2,'soft_e2_threshold':ts})
  for name,p,t in [('hard_twostage_e2',ph,.5),('soft_twostage_e2',ps,ts)]:
   r=metrics(y,p,t,g);r.update(split='validation',method=name);val_rows.append(r)
 except Exception as e:
  ts_available=False;locks['twostage_validation_status']=f'NOT_RUN: {e}'
 # Internal test
 maxt=prep(pd.read_csv(paths['max_test']));swint=prep(pd.read_csv(paths['swin_test']));maxt,swint=align(maxt,swint)
 p_mt=probcol(maxt,['p_direct_mean3','probability_mean']);p_st=probcol(swint,['p_direct_mean3','probability_mean']);p_e2t=(p_mt+p_st)/2
 # Apply Validation-locked Two-Stage Ensemble-2 rules to Internal test.
 p1_mt=probcol(maxt,['p_stage1_mean3']);p2_mt=probcol(maxt,['p_stage2_mean3'])
 p1_st=probcol(swint,['p_stage1_mean3']);p2_st=probcol(swint,['p_stage2_mean3'])
 p1_e2t=(p1_mt+p1_st)/2;p2_e2t=(p2_mt+p2_st)/2
 psoft_e2t=p1_e2t*p2_e2t
 phard_e2t=((p1_e2t>=locks['stage1_e2_threshold'])&(p2_e2t>=locks['stage2_e2_threshold'])).astype(float)
 # Original3 alignment
 org=prep(pd.read_csv(paths['original3']));maxt,org=align(maxt,org);maxt,swint=align(maxt,swint);p_org=probcol(org,['balanced_original3_probability'])
 rows=[];preds={'maxvit_direct':p_mt,'swinv2_direct':p_st,'direct_ensemble2':p_e2t,'hard_twostage_e2':phard_e2t,'soft_twostage_e2':psoft_e2t,'original3':p_org};thresholds={'maxvit_direct':0.4975006282,'swinv2_direct':0.3266344965,'direct_ensemble2':t_e2,'hard_twostage_e2':.5,'soft_twostage_e2':locks['soft_e2_threshold'],'original3':.41}
 for name,p in preds.items():
  r=metrics(maxt._y.to_numpy(),p,thresholds[name],maxt._grade.to_numpy());r.update(split='internal_test',method=name);rows.append(r)
 # patient metrics
 prows=[]
 for name,p in preds.items():
  q=pmax(maxt,p);r=metrics(q.y.to_numpy(),q.p.to_numpy(),thresholds[name]);r.update(split='internal_test',method=name,unit='patient_max');prows.append(r)
 # comparisons against Max and Original3, plus E2 versus Original3
 comps=[('maxvit_direct','direct_ensemble2'),('original3','direct_ensemble2'),('swinv2_direct','direct_ensemble2'),('direct_ensemble2','hard_twostage_e2'),('direct_ensemble2','soft_twostage_e2'),('maxvit_direct','hard_twostage_e2'),('maxvit_direct','soft_twostage_e2')]
 ci=[];corr=[]
 for a,b in comps:
  for z in boot_diff(maxt,preds[a],thresholds[a],preds[b],thresholds[b],True):z.update(base=a,comparison=b);ci.append(z)
  z=correction(maxt,preds[a],thresholds[a],preds[b],thresholds[b]);z.update(base=a,comparison=b);corr.append(z)
 # holm
 adj=holm_adjust([r['mcnemar_raw_p'] for r in corr])
 for r,a in zip(corr,adj):r['holm_adjusted_p']=a
 # save row predictions and audits
 out=maxt[['_key','_pid','_eye','_y','_grade']].copy();out.columns=['key','patient_id','eye','y_true','dr_grade']
 for n,p in preds.items():out[n+'_probability']=p;out[n+'_prediction']=(p>=thresholds[n]).astype(int)
 out.to_csv(OUT/'ENSEMBLE2_INTERNAL_TEST_ROW_PREDICTIONS.csv',index=False)
 pd.DataFrame(val_rows).to_csv(OUT/'ENSEMBLE2_VALIDATION_LOCK_METRICS.csv',index=False)
 pd.DataFrame(rows).to_csv(OUT/'ENSEMBLE2_INTERNAL_TEST_METRICS.csv',index=False)
 pd.DataFrame(prows).to_csv(OUT/'ENSEMBLE2_INTERNAL_TEST_PATIENT_METRICS.csv',index=False)
 pd.DataFrame(ci).to_csv(OUT/'ENSEMBLE2_PAIRED_BOOTSTRAP_95CI.csv',index=False)
 pd.DataFrame(corr).to_csv(OUT/'ENSEMBLE2_CORRECTION_HARM_MCNEMAR.csv',index=False)
 audit={'decision':'PASS','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'bootstrap_repetitions':B,'files':{k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()},'validation_n':len(maxv),'internal_test_n':len(maxt),'internal_positive':int(maxt._y.sum()),'internal_patients':int(maxt._pid.nunique()),'original3_probability':'balanced_original3_probability','original3_threshold':.41,'locks':locks,'twostage_e2_validation_available':ts_available,'twostage_e2_internal_test_included':True}
 (OUT/'ENSEMBLE2_AUDIT_AND_LOCK.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 (OUT/'RUN_COMPLETE.json').write_text(json.dumps({'decision':'PASS','output':str(OUT)},indent=2),encoding='utf-8')
 print(json.dumps({'decision':'PASS','output':str(OUT),'locks':locks},indent=2))
if __name__=='__main__':main()
