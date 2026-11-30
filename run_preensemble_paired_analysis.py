from pathlib import Path
import hashlib, json, math, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
warnings.filterwarnings('ignore')

ROOT=Path(__file__).resolve().parent
INP=ROOT/'statistical_inputs'
OUT=ROOT/'statistical_analysis_outputs_20261025'
B=5000
SEED=20261025
EXPECTED={
 'internal_test':(3514,680), 'holdout':(3514,695), 'idrid':(103,64),
 'messidor2':(1744,457), 'aptos':(3662,1487)
}
FILES={
 ('internal_test','maxvit'):'MAXVIT_internal_test_LOCKED_PREDICTIONS.csv',
 ('internal_test','swinv2'):'SWINV2_internal_test_LOCKED_PREDICTIONS.csv',
 ('holdout','maxvit'):'MAXVIT_external_holdout_LOCKED_PREDICTIONS.csv',
 ('holdout','swinv2'):'SWINV2_external_holdout_LOCKED_PREDICTIONS.csv',
 ('idrid','maxvit'):'MAXVIT_IDRID_OFFICIAL_TEST_PREDICTIONS.csv',
 ('idrid','swinv2'):'SWINV2_IDRID_OFFICIAL_TEST_PREDICTIONS.csv',
 ('messidor2','maxvit'):'MAXVIT_MESSIDOR2_PREDICTIONS.csv',
 ('messidor2','swinv2'):'SWINV2_MESSIDOR2_PREDICTIONS.csv',
 ('aptos','maxvit'):'MAXVIT_APTOS_PREDICTIONS.csv',
 ('aptos','swinv2'):'SWINV2_APTOS_PREDICTIONS.csv',
}
COMPS=[
 ('maxvit_direct','maxvit_hard'),('maxvit_direct','maxvit_soft'),
 ('maxvit_direct','swinv2_direct'),('swinv2_direct','swinv2_hard'),
 ('swinv2_direct','swinv2_soft')]

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def first(cols,names):
 low={str(c).lower():c for c in cols}
 for n in names:
  if n.lower() in low:return low[n.lower()]
 return None
def norm_bool(s):return s.astype(str).str.lower().isin(['true','1','1.0','yes'])
def load_one(ds,model,path):
 d=pd.read_csv(path)
 y=first(d.columns,['direct_target_geq2','label_geq2','y_true','target'])
 g=first(d.columns,['dr_grade','adjudicated_dr_grade','diagnosis','grade'])
 pid=first(d.columns,['patient_id','patient_id_external','patient'])
 eye=first(d.columns,['eye','laterality'])
 iid=first(d.columns,['image_id','image_name','sample_key','id_code','image_stem'])
 ip=first(d.columns,['image_path','original_path','path'])
 pdirect=first(d.columns,['p_direct_mean3','prob_direct_mean3','direct_prob'])
 psoft=first(d.columns,['p_soft_mean_products','p_soft_product','soft_prob'])
 phard=first(d.columns,['pred_hard_mean3','hard_pred'])
 p1=first(d.columns,['p_stage1_mean3','stage1_prob'])
 p2=first(d.columns,['p_stage2_mean3','stage2_prob'])
 required={'y':y,'grade':g,'direct':pdirect,'soft':psoft,'hard':phard,'stage1':p1,'stage2':p2}
 miss=[k for k,v in required.items() if v is None]
 if miss:raise KeyError(f'{path.name}: missing semantic columns {miss}; columns={list(d.columns)}')
 out=pd.DataFrame({
  'dataset':ds,'model':model,'row_original':np.arange(len(d)),
  'y':pd.to_numeric(d[y],errors='raise').astype(int),
  'grade':pd.to_numeric(d[g],errors='raise').astype(int),
  'p_direct':pd.to_numeric(d[pdirect],errors='raise').astype(float),
  'p_soft':pd.to_numeric(d[psoft],errors='raise').astype(float),
  'pred_hard':pd.to_numeric(d[phard],errors='raise').astype(int),
  'p_stage1':pd.to_numeric(d[p1],errors='raise').astype(float),
  'p_stage2':pd.to_numeric(d[p2],errors='raise').astype(float),
 })
 out['patient_id']=d[pid].astype(str) if pid else ''
 out['eye']=d[eye].astype(str) if eye else ''
 out['image_id']=d[iid].astype(str) if iid else ''
 out['image_path']=d[ip].astype(str) if ip else ''
 # Build stable key, preferring image ID/path. Do not use row unless no identifier exists.
 key=out.image_id.where(~out.image_id.isin(['','nan','None']),out.image_path)
 key=key.where(~key.isin(['','nan','None']),out.row_original.astype(str))
 out['sample_key']=key.astype(str).str.lower().str.replace('\\','/',regex=False)
 return d,out,required,pid,eye,iid

def metric(y,pred,score=None):
 tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 r={'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'specificity':tn/(tn+fp) if tn+fp else np.nan,'f1':f1_score(y,pred,zero_division=0),'fp':int(fp),'fn':int(fn)}
 r['auroc']=roc_auc_score(y,score) if score is not None and len(np.unique(y))==2 else np.nan
 return r

def percentile(a):return (float(np.nanpercentile(a,2.5)),float(np.nanpercentile(a,97.5)))
def holm(pvals):
 m=len(pvals);order=np.argsort(pvals);adj=np.empty(m);prev=0
 for rank,idx in enumerate(order):
  v=min(1.0,(m-rank)*pvals[idx]);v=max(v,prev);adj[idx]=v;prev=v
 return adj

def main():
 OUT.mkdir(exist_ok=True)
 audit=[];data={}; fatal=[]
 for (ds,m),fn in FILES.items():
  p=INP/fn
  if not p.exists():fatal.append(f'Missing {p}');continue
  try:
   raw,d,sem,pid,eye,iid=load_one(ds,m,p); n,pos=EXPECTED[ds]
   probs_ok=bool(d[['p_direct','p_soft','p_stage1','p_stage2']].apply(lambda x:x.between(0,1).all()).all())
   a={'dataset':ds,'model':m,'file':fn,'sha256':sha(p),'rows':len(d),'positive':int(d.y.sum()),'grade_counts':json.dumps(d.grade.value_counts().sort_index().to_dict()),'duplicate_sample_key':int(d.sample_key.duplicated().sum()),'missing_required_values':int(d[['y','grade','p_direct','p_soft','pred_hard','p_stage1','p_stage2']].isna().sum().sum()),'probabilities_in_0_1':probs_ok,'patient_column':pid or '','eye_column':eye or '','image_column':iid or '','status':'PASS'}
   if len(d)!=n or int(d.y.sum())!=pos or d.sample_key.duplicated().any() or not probs_ok:a['status']='FAIL';fatal.append(f'Count/key/probability failure: {fn}')
   audit.append(a);data[(ds,m)]=d
  except Exception as e:fatal.append(f'{fn}: {type(e).__name__}: {e}')
 pd.DataFrame(audit).to_csv(OUT/'INPUT_FILE_AUDIT.csv',index=False)
 # Cross-model alignment
 align=[]
 for ds in EXPECTED:
  if (ds,'maxvit') not in data or (ds,'swinv2') not in data:continue
  a=data[(ds,'maxvit')];b=data[(ds,'swinv2')]
  ma=a.set_index('sample_key');mb=b.set_index('sample_key'); common=ma.index.intersection(mb.index)
  row={'dataset':ds,'maxvit_n':len(a),'swinv2_n':len(b),'common_n':len(common),'missing_in_maxvit':len(mb.index.difference(ma.index)),'missing_in_swinv2':len(ma.index.difference(mb.index)),'y_mismatch':int((ma.loc[common,'y']!=mb.loc[common,'y']).sum()),'grade_mismatch':int((ma.loc[common,'grade']!=mb.loc[common,'grade']).sum()),'status':'PASS'}
  if row['common_n']!=EXPECTED[ds][0] or row['missing_in_maxvit'] or row['missing_in_swinv2'] or row['y_mismatch'] or row['grade_mismatch']:row['status']='FAIL';fatal.append(f'Cross-model alignment failed: {ds}')
  align.append(row)
 pd.DataFrame(align).to_csv(OUT/'CROSS_MODEL_ALIGNMENT_AUDIT.csv',index=False)
 summary={'decision':'FAIL' if fatal else 'PASS','fatal':fatal,'expected':EXPECTED,'bootstrap_replicates':B,'seed':SEED}
 (OUT/'AUDIT_SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 if fatal:raise RuntimeError('Input audit FAILED. See statistical_analysis_outputs_20261025/AUDIT_SUMMARY.json')

 rng=np.random.default_rng(SEED); point=[];boots=[];mcn=[];corr=[];g2=[];g1=[];stage=[];cases=[];pat_point=[];pat_boot=[];pat_corr=[]
 for ds in EXPECTED:
  M=data[(ds,'maxvit')].set_index('sample_key').sort_index();S=data[(ds,'swinv2')].set_index('sample_key').sort_index()
  assert np.array_equal(M.y.values,S.y.values)
  y=M.y.values;grade=M.grade.values
  # direct threshold already encoded nowhere; derive predictions using official locked runner agreement via available hard? Direct pred columns may exist in raw but normalized loader omitted.
  # Use thresholds locked in runner.
  th={'maxvit':{'direct':0.4975006282,'soft':0.5127346391},'swinv2':{'direct':0.3266344965,'soft':0.4953737348}}
  meth={
   'maxvit_direct':(M.p_direct.values>=th['maxvit']['direct'],M.p_direct.values),
   'maxvit_hard':(M.pred_hard.values.astype(bool),M.pred_hard.values.astype(float)),
   'maxvit_soft':(M.p_soft.values>=th['maxvit']['soft'],M.p_soft.values),
   'swinv2_direct':(S.p_direct.values>=th['swinv2']['direct'],S.p_direct.values),
   'swinv2_hard':(S.pred_hard.values.astype(bool),S.pred_hard.values.astype(float)),
   'swinv2_soft':(S.p_soft.values>=th['swinv2']['soft'],S.p_soft.values),
  }
  for name,(pr,sc) in meth.items():
   r=metric(y,pr,sc);r.update(dataset=ds,method=name,unit='image');point.append(r)
  for base,comp in COMPS:
   pa,sa=meth[base];pb,sb=meth[comp]
   ra=metric(y,pa,sa);rb=metric(y,pb,sb)
   before_right=(pa==y);after_right=(pb==y); correction=(~before_right)&after_right;harm=before_right&(~after_right)
   bcnt=int(correction.sum());ccnt=int(harm.sum());pval=binomtest(min(bcnt,ccnt),bcnt+ccnt,.5).pvalue if bcnt+ccnt else 1.0
   mcn.append({'dataset':ds,'base':base,'comparison':comp,'correction':bcnt,'harm':ccnt,'net':bcnt-ccnt,'mcnemar_exact_p':pval})
   corr.append({'dataset':ds,'base':base,'comparison':comp,'n':len(y),'correction':bcnt,'harm':ccnt,'net':bcnt-ccnt,'positive_correction':int((correction&(y==1)).sum()),'positive_harm':int((harm&(y==1)).sum()),'negative_correction':int((correction&(y==0)).sum()),'negative_harm':int((harm&(y==0)).sum())})
   gm=grade==2;g2.append({'dataset':ds,'base':base,'comparison':comp,'grade2_n':int(gm.sum()),'base_recall':float(pa[gm].mean()) if gm.any() else np.nan,'comparison_recall':float(pb[gm].mean()) if gm.any() else np.nan,'difference':float(pb[gm].mean()-pa[gm].mean()) if gm.any() else np.nan,'correction':int((correction&gm).sum()),'harm':int((harm&gm).sum())})
   gm1=grade==1;g1.append({'dataset':ds,'base':base,'comparison':comp,'grade1_n':int(gm1.sum()),'base_referral_rate':float(pa[gm1].mean()) if gm1.any() else np.nan,'comparison_referral_rate':float(pb[gm1].mean()) if gm1.any() else np.nan,'difference':float(pb[gm1].mean()-pa[gm1].mean()) if gm1.any() else np.nan})
   for i in np.where(correction|harm)[0]:
    src=M.iloc[i] if base.startswith('maxvit') or comp.startswith('maxvit') else S.iloc[i]
    cases.append({'dataset':ds,'sample_key':M.index[i],'patient_id':M.patient_id.iloc[i],'eye':M.eye.iloc[i],'image_id':M.image_id.iloc[i],'grade':int(grade[i]),'y':int(y[i]),'base':base,'comparison':comp,'case_type':'correction' if correction[i] else 'harm','base_pred':int(pa[i]),'comparison_pred':int(pb[i]),'maxvit_p_direct':M.p_direct.iloc[i],'maxvit_p_stage1':M.p_stage1.iloc[i],'maxvit_p_stage2':M.p_stage2.iloc[i],'maxvit_p_soft':M.p_soft.iloc[i],'swinv2_p_direct':S.p_direct.iloc[i],'swinv2_p_stage1':S.p_stage1.iloc[i],'swinv2_p_stage2':S.p_stage2.iloc[i],'swinv2_p_soft':S.p_soft.iloc[i]})
   # bootstrap: patient cluster when verified patient IDs exist, otherwise image
   pid=M.patient_id.astype(str).values
   patient_ok=ds in ['internal_test','holdout','messidor2'] and not pd.Series(pid).isin(['','nan','None']).any() and pd.Series(pid).nunique()<len(pid)
   units=np.unique(pid) if patient_ok else np.arange(len(y))
   vals={k:[] for k in ['accuracy','precision','recall','specificity','f1','auroc','fn','grade2_recall','correction_minus_harm']}
   for _ in range(B):
    draw=rng.choice(units,size=len(units),replace=True)
    if patient_ok:
     idx=np.concatenate([np.where(pid==u)[0] for u in draw])
    else: idx=draw.astype(int)
    raa=metric(y[idx],pa[idx],sa[idx]);rbb=metric(y[idx],pb[idx],sb[idx])
    for k in ['accuracy','precision','recall','specificity','f1','auroc']:vals[k].append(rbb[k]-raa[k])
    vals['fn'].append(rbb['fn']-raa['fn'])
    gg=grade[idx]==2;vals['grade2_recall'].append(float(pb[idx][gg].mean()-pa[idx][gg].mean()) if gg.any() else np.nan)
    br=(pa[idx]==y[idx]);ar=(pb[idx]==y[idx]);vals['correction_minus_harm'].append(float(((~br)&ar).sum()-(br&(~ar)).sum()))
   for k,v in vals.items():
    lo,hi=percentile(v);boots.append({'dataset':ds,'base':base,'comparison':comp,'sampling_unit':'patient_cluster' if patient_ok else 'image','metric':k,'difference':(rb[k]-ra[k]) if k in rb else (rb['fn']-ra['fn'] if k=='fn' else (float(pb[grade==2].mean()-pa[grade==2].mean()) if k=='grade2_recall' else bcnt-ccnt)),'ci_low':lo,'ci_high':hi})
  # stage error summaries per model hard path
  for model,D in [('maxvit',M),('swinv2',S)]:
   t1=0.5452351868 if model=='maxvit' else 0.4363412261;t2=0.4937170843 if model=='maxvit' else 0.5540198386
   pos=y==1;s1=D.p_stage1.values>=t1;s2=D.p_stage2.values>=t2
   stage.append({'dataset':ds,'model':model,'referable_n':int(pos.sum()),'stage1_dropout_fn':int((pos&(~s1)).sum()),'stage1_pass_stage2_fn':int((pos&s1&(~s2)).sum()),'hard_tp':int((pos&s1&s2).sum()),'grade2_stage1_dropout':int(((grade==2)&(~s1)).sum()),'grade2_stage2_fn_after_pass':int(((grade==2)&s1&(~s2)).sum())})
  # patient point/bootstrap only where verified
  pid=M.patient_id.astype(str)
  if ds in ['internal_test','holdout','messidor2'] and not pid.isin(['','nan','None']).any() and pid.nunique()<len(pid):
   for name,(pr,sc) in meth.items():
    z=pd.DataFrame({'pid':pid.values,'y':y,'pred':pr.astype(int),'score':sc}).groupby('pid',as_index=False).agg(y=('y','max'),pred=('pred','max'),score=('score','max'))
    r=metric(z.y.values,z.pred.values,z.score.values);r.update(dataset=ds,method=name,unit='patient_max',patients=len(z));pat_point.append(r)
   # patient paired correction/harm + bootstrap differences
   patient_methods={}
   for name,(pr,sc) in meth.items():
    patient_methods[name]=pd.DataFrame({'pid':pid.values,'y':y,'pred':pr.astype(int),'score':sc}).groupby('pid',as_index=False).agg(y=('y','max'),pred=('pred','max'),score=('score','max')).set_index('pid')
   for base,comp in COMPS:
    A=patient_methods[base].sort_index();C=patient_methods[comp].loc[A.index]
    yy=A.y.values;pa=A.pred.values.astype(bool);pb=C.pred.values.astype(bool);sa=A.score.values;sb=C.score.values
    br=pa==yy;ar=pb==yy;co=(~br)&ar;ha=br&(~ar)
    pat_corr.append({'dataset':ds,'base':base,'comparison':comp,'patients':len(yy),'correction':int(co.sum()),'harm':int(ha.sum()),'net':int(co.sum()-ha.sum()),'mcnemar_exact_p':binomtest(min(int(co.sum()),int(ha.sum())),int(co.sum()+ha.sum()),.5).pvalue if co.sum()+ha.sum() else 1.0})
    vals={k:[] for k in ['accuracy','recall','specificity','f1','auroc','fn']}
    for _ in range(B):
     idx=rng.integers(0,len(yy),len(yy));ra=metric(yy[idx],pa[idx],sa[idx]);rb=metric(yy[idx],pb[idx],sb[idx])
     for k in ['accuracy','recall','specificity','f1','auroc']:vals[k].append(rb[k]-ra[k])
     vals['fn'].append(rb['fn']-ra['fn'])
    ra=metric(yy,pa,sa);rb=metric(yy,pb,sb)
    for k,v in vals.items():
     lo,hi=percentile(v);pat_boot.append({'dataset':ds,'base':base,'comparison':comp,'metric':k,'difference':rb[k]-ra[k] if k!='fn' else rb['fn']-ra['fn'],'ci_low':lo,'ci_high':hi})
 # Holm within each dataset over five McNemar comparisons
 mdf=pd.DataFrame(mcn);mdf['holm_p']=np.nan
 for ds,idx in mdf.groupby('dataset').groups.items():mdf.loc[idx,'holm_p']=holm(mdf.loc[idx,'mcnemar_exact_p'].values)
 pd.DataFrame(point).to_csv(OUT/'PAIRED_POINT_ESTIMATES.csv',index=False)
 pd.DataFrame(boots).to_csv(OUT/'PAIRED_BOOTSTRAP_95CI.csv',index=False)
 mdf.to_csv(OUT/'MCNEMAR_EXACT_AND_HOLM.csv',index=False)
 pd.DataFrame(corr).to_csv(OUT/'CORRECTION_HARM_SUMMARY.csv',index=False)
 pd.DataFrame(g2).to_csv(OUT/'GRADE2_CORRECTION_HARM.csv',index=False)
 pd.DataFrame(g1).to_csv(OUT/'GRADE1_REFERRAL_HARM.csv',index=False)
 pd.DataFrame(stage).to_csv(OUT/'STAGE1_DROPOUT_STAGE2_FN_SUMMARY.csv',index=False)
 pd.DataFrame(cases).to_csv(OUT/'ERROR_CASES_IMAGE_LEVEL.csv',index=False)
 pd.DataFrame(pat_point).to_csv(OUT/'PATIENT_LEVEL_POINT_ESTIMATES.csv',index=False)
 pd.DataFrame(pat_boot).to_csv(OUT/'PATIENT_LEVEL_PAIRED_BOOTSTRAP_95CI.csv',index=False)
 pd.DataFrame(pat_corr).to_csv(OUT/'PATIENT_LEVEL_CORRECTION_HARM.csv',index=False)
 complete={'decision':'PASS','completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'input_files':len(FILES),'datasets':list(EXPECTED),'comparisons':COMPS,'bootstrap_replicates':B,'output':str(OUT)}
 (OUT/'RUN_COMPLETE.json').write_text(json.dumps(complete,indent=2),encoding='utf-8')
 print(json.dumps(complete,indent=2))
if __name__=='__main__':main()
