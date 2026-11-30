from pathlib import Path
import json, hashlib, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'ensemble_failure_diagnostics_20261109'
MAX_T=0.4975006282; SWIN_T=0.3266344965
WD=0.6; WS=0.4; WD_T=0.45562728270888325
WH=0.9; WHS=0.1; S1_T=0.48602499849706265; S2_T=0.5035807649294535
WSOFT=0.7; WSSOFT=0.3; SOFT_T=0.5276511825947965

def find(name):
 for p in [ROOT/name,ROOT/'statistical_inputs'/name,ROOT/'ensemble2_inputs'/name,ROOT/'ensemble2_weighted_outputs_20261109'/name]:
  if p.exists():return p
 h=list(ROOT.rglob(name))
 if len(h)==1:return h[0]
 raise FileNotFoundError(f'{name}: {h}')

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def eye(x):
 s=str(x).lower().strip();return 'left' if s in ['l','left','os','0'] else ('right' if s in ['r','right','od','1'] else s)

def prep(path):
 d=pd.read_csv(path)
 pid=(d['patient_id'] if 'patient_id' in d else d['patient_id_external']).astype(str).str.replace(r'\.0$','',regex=True)
 e=(d['eye'] if 'eye' in d else d['eye_norm']).map(eye)
 d['_key']=pid+'_'+e;d['_pid']=pid;d['_eye']=e
 d['_y']=pd.to_numeric(d['direct_target_geq2'] if 'direct_target_geq2' in d else d['y_true']).astype(int)
 d['_grade']=pd.to_numeric(d['dr_grade'])
 if d._key.duplicated().any():raise RuntimeError('duplicate key')
 return d.set_index('_key',drop=False)

def q(v):
 a=np.asarray(v,float)
 return {'mean':float(a.mean()),'sd':float(a.std(ddof=1)),'q05':float(np.quantile(a,.05)),'q25':float(np.quantile(a,.25)),'median':float(np.quantile(a,.5)),'q75':float(np.quantile(a,.75)),'q95':float(np.quantile(a,.95))}

def main():
 OUT.mkdir(exist_ok=True)
 pm=find('MAXVIT_internal_test_LOCKED_PREDICTIONS.csv');ps=find('SWINV2_internal_test_LOCKED_PREDICTIONS.csv')
 m=prep(pm);s=prep(ps)
 if set(m.index)!=set(s.index):raise RuntimeError('key mismatch')
 s=s.loc[m.index]
 if not np.array_equal(m._y,s._y):raise RuntimeError('label mismatch')
 # probabilities
 pM=m.p_direct_mean3.to_numpy(float);pS=s.p_direct_mean3.to_numpy(float);y=m._y.to_numpy();g=m._grade.to_numpy()
 pD=WD*pM+WS*pS
 p1M=m.p_stage1_mean3.to_numpy(float);p1S=s.p_stage1_mean3.to_numpy(float);p2M=m.p_stage2_mean3.to_numpy(float);p2S=s.p_stage2_mean3.to_numpy(float)
 p1H=WH*p1M+WHS*p1S;p2H=WH*p2M+WHS*p2S;predH=(p1H>=S1_T)&(p2H>=S2_T)
 p1Soft=WSOFT*p1M+WSSOFT*p1S;p2Soft=WSOFT*p2M+WSSOFT*p2S;pSoft=p1Soft*p2Soft
 predM=pM>=MAX_T;predS=pS>=SWIN_T;predD=pD>=WD_T;predSoft=pSoft>=SOFT_T
 # image-level disagreement and correctness groups
 correctM=predM==y;correctS=predS==y
 groups=np.select([correctM&correctS,correctM&~correctS,~correctM&correctS,~correctM&~correctS],['both_correct','maxvit_only_correct','swinv2_only_correct','both_wrong'],default='unclassified')
 rows=[]
 for subset,mask in [('all',np.ones(len(y),bool)),('positive',y==1),('negative',y==0),('grade2',g==2),('grade1',g==1)]:
  for gr in ['both_correct','maxvit_only_correct','swinv2_only_correct','both_wrong']:
   rows.append({'subset':subset,'group':gr,'n':int((mask&(groups==gr)).sum()),'rate':float((mask&(groups==gr)).sum()/mask.sum())})
 pd.DataFrame(rows).to_csv(OUT/'MODEL_DISAGREEMENT_SUMMARY.csv',index=False)
 # transitions from MaxViT to weighted direct
 trans=[];labels=[]
 for i in range(len(y)):
  if predM[i]==y[i] and predD[i]!=y[i]:typ='harm'
  elif predM[i]!=y[i] and predD[i]==y[i]:typ='correction'
  elif predM[i]==predD[i]:typ='unchanged'
  else:typ='changed_no_correctness_gain'
  labels.append(typ)
  if typ!='unchanged':
   trans.append({'key':m.iloc[i]._key,'patient_id':m.iloc[i]._pid,'eye':m.iloc[i]._eye,'dr_grade':int(g[i]),'y_true':int(y[i]),'maxvit_probability':pM[i],'swinv2_probability':pS[i],'weighted_probability':pD[i],'maxvit_margin':pM[i]-MAX_T,'weighted_margin':pD[i]-WD_T,'swin_minus_max':pS[i]-pM[i],'transition':typ})
 pd.DataFrame(trans).to_csv(OUT/'MAXVIT_TO_WEIGHTED_DIRECT_TRANSITIONS.csv',index=False)
 # score geometry summaries
 geom=[]
 masks={'all':np.ones(len(y),bool),'grade0':g==0,'grade1':g==1,'grade2':g==2,'grade3':g==3,'grade4':g==4,'maxvit_tp_harmed':(predM==1)&(y==1)&(predD==0),'maxvit_fn_corrected':(predM==0)&(y==1)&(predD==1),'maxvit_tn_harmed':(predM==0)&(y==0)&(predD==1),'maxvit_fp_corrected':(predM==1)&(y==0)&(predD==0)}
 for name,mask in masks.items():
  if not mask.any():continue
  for score_name,score in [('maxvit',pM),('swinv2',pS),('weighted_direct',pD),('swin_minus_max',pS-pM),('maxvit_margin',pM-MAX_T),('weighted_margin',pD-WD_T)]:
   r={'subset':name,'score':score_name,'n':int(mask.sum())};r.update(q(score[mask]));geom.append(r)
 pd.DataFrame(geom).to_csv(OUT/'SCORE_GEOMETRY_SUMMARY.csv',index=False)
 # routing audit by grade
 route=[]
 for grade in range(5):
  mask=g==grade
  route.append({'grade':grade,'n':int(mask.sum()),'stage1_pass_rate':float((p1H[mask]>=S1_T).mean()),'stage2_positive_rate_all':float((p2H[mask]>=S2_T).mean()),'stage2_positive_given_stage1':float((p2H[mask][p1H[mask]>=S1_T]>=S2_T).mean()) if (p1H[mask]>=S1_T).any() else np.nan,'hard_positive_rate':float(predH[mask].mean()),'soft_positive_rate':float(predSoft[mask].mean()),'direct_positive_rate':float(predD[mask].mean())})
 pd.DataFrame(route).to_csv(OUT/'GRADEWISE_ROUTING_AUDIT.csv',index=False)
 # Stage loss decomposition for referable and grade2
 loss=[]
 for name,mask in [('referable',y==1),('grade2',g==2),('grade3plus',g>=3)]:
  s1drop=mask&(p1H<S1_T);s2fn=mask&(p1H>=S1_T)&(p2H<S2_T);tp=mask&predH
  loss.append({'subset':name,'n':int(mask.sum()),'stage1_dropout':int(s1drop.sum()),'stage2_fn_after_pass':int(s2fn.sum()),'hard_tp':int(tp.sum()),'stage1_share_of_fn':float(s1drop.sum()/(s1drop.sum()+s2fn.sum())) if s1drop.sum()+s2fn.sum() else np.nan})
 pd.DataFrame(loss).to_csv(OUT/'STAGE_LOSS_DECOMPOSITION.csv',index=False)
 # patient disagreement: max scores
 z=pd.DataFrame({'pid':m._pid.to_numpy(),'y':y,'grade':g,'pM':pM,'pS':pS,'pD':pD,'p1H':p1H,'p2H':p2H,'pSoft':pSoft}).groupby('pid',as_index=False).agg(y=('y','max'),grade=('grade','max'),pM=('pM','max'),pS=('pS','max'),pD=('pD','max'),p1H=('p1H','max'),p2H=('p2H','max'),pSoft=('pSoft','max'))
 z['predM']=z.pM>=MAX_T;z['predS']=z.pS>=SWIN_T;z['predD']=z.pD>=WD_T;z['predH']=(z.p1H>=S1_T)&(z.p2H>=S2_T);z['predSoft']=z.pSoft>=SOFT_T
 prows=[]
 for a,b in [('predM','predD'),('predD','predH'),('predD','predSoft')]:
  ca=z[a].astype(int)==z.y;cb=z[b].astype(int)==z.y
  prows.append({'base':a,'comparison':b,'correction':int((~ca&cb).sum()),'harm':int((ca&~cb).sum()),'net':int((~ca&cb).sum()-(ca&~cb).sum()),'positive_correction':int(((~ca)&cb&(z.y==1)).sum()),'positive_harm':int((ca&(~cb)&(z.y==1)).sum()),'negative_correction':int(((~ca)&cb&(z.y==0)).sum()),'negative_harm':int((ca&(~cb)&(z.y==0)).sum())})
 pd.DataFrame(prows).to_csv(OUT/'PATIENT_TRANSITION_SUMMARY.csv',index=False)
 # correlations and double faults
 corr=[]
 for subset,mask in [('all',np.ones(len(y),bool)),('positive',y==1),('grade2',g==2),('negative',y==0)]:
  corr.append({'subset':subset,'n':int(mask.sum()),'pearson_probability':float(np.corrcoef(pM[mask],pS[mask])[0,1]),'prediction_disagreement_rate':float((predM[mask]!=predS[mask]).mean()),'double_fault_rate':float(((predM[mask]!=y[mask])&(predS[mask]!=y[mask])).mean()),'maxvit_only_error_rate':float(((predM[mask]!=y[mask])&(predS[mask]==y[mask])).mean()),'swin_only_error_rate':float(((predM[mask]==y[mask])&(predS[mask]!=y[mask])).mean())})
 pd.DataFrame(corr).to_csv(OUT/'CORRELATION_DOUBLE_FAULT.csv',index=False)
 # Decision synthesis with explicit gates
 allcorr=pd.DataFrame(rows)
 c_all=pd.DataFrame(corr).set_index('subset')
 harmed=int(((predM==1)&(y==1)&(predD==0)).sum());corrected=int(((predM==0)&(y==1)&(predD==1)).sum())
 stage1_share=float(pd.DataFrame(loss).set_index('subset').loc['referable','stage1_share_of_fn'])
 decision={'decision':'DIAGNOSIS_COMPLETE','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'inputs':{'maxvit':{'path':str(pm),'sha256':sha(pm)},'swinv2':{'path':str(ps),'sha256':sha(ps)}},'n_images':len(y),'n_patients':int(m._pid.nunique()),'findings':{'probability_correlation_all':float(c_all.loc['all','pearson_probability']),'probability_correlation_grade2':float(c_all.loc['grade2','pearson_probability']),'double_fault_grade2':float(c_all.loc['grade2','double_fault_rate']),'maxvit_grade2_tp_harmed_by_weighted_direct':harmed,'maxvit_grade2_or_positive_fn_corrected_by_weighted_direct':corrected,'hard_stage1_share_of_referable_fn':stage1_share},'gates':{'further_weight_search':'NO_GO','conditional_or_confidence_gating_without_new_validation':'NO_GO','stage_threshold_retuning_on_internal_test':'PROHIBITED','move_to_multiview_swinv2':'GO_IF_REFERENCE_PROTOCOL_LOCKED'},'recommended_multiview_targets':['Improve SwinV2 Grade-2 probability margin without increasing Grade-1 referral','Reduce SwinV2-only errors and Grade-2 double faults relative to MaxViT','Evaluate single-view versus multi-view SwinV2 Direct first','Only re-evaluate Ensemble-2 if multi-view SwinV2 demonstrates new correction with limited harm on Validation and protected test']}
 (OUT/'DIAGNOSTIC_DECISION.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
 (OUT/'RUN_COMPLETE.json').write_text(json.dumps({'decision':'PASS','output':str(OUT)},indent=2),encoding='utf-8')
 print(json.dumps(decision,indent=2))
if __name__=='__main__':main()
