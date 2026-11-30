from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'analysis_inference_cost_v1'
cost=pd.read_csv(OUT/'MODEL_FORWARD_COST.csv')
def find(name,preferred=()):
 for rel in preferred:
  p=ROOT/rel/name
  if p.is_file():return p
 hits=list(ROOT.rglob(name))
 if not hits:raise FileNotFoundError(name)
 return hits[0]
def ms(k,cond):
 b=1 if cond=='batch1' else {'maxvit_sv':8,'swinv2_sv':16,'swinv2_mv':4}[k]
 return float(cost[(cost.model_key==k)&(cost.batch==b)].per_image_ms.iloc[0])
def add(rows,ds,cond,name,rate,s1,s2):
 worst=s1+s2;real=s1+rate*s2
 rows.append(dict(dataset=ds,condition=cond,configuration=name,stage1_pass_rate=rate,stage1_ms=s1,stage2_ms=s2,worst_case_ms=worst,real_cascade_ms=real,savings_pct=100*(1-real/worst)))
sets=[
 ('Messidor-2',find('PROPOSED_EQUAL_50_50_MESSIDOR2_LOCKED_PREDICTIONS.csv',('evaluation_external_messidor2_proposed_locked_v1',)),find('MESSIDOR2_NEW2_VS_PROPOSED_ALIGNED_PREDICTIONS.csv',('analysis_messidor2_new2_vs_proposed_locked_v1',))),
 ('IDRiD',find('PROPOSED_EQUAL_50_50_IDRID_OFFICIAL_TEST_LOCKED_PREDICTIONS.csv',('evaluation_external_idrid_proposed_locked_v1',)),find('IDRID_NEW2_VS_PROPOSED_ALIGNED_PREDICTIONS.csv',('analysis_idrid_new2_vs_proposed_locked_v1',))),
 ('APTOS',find('PROPOSED_EQUAL_50_50_APTOS_LOCKED_PREDICTIONS.csv',('evaluation_external_aptos_proposed_locked_v1',)),None)]
rows=[]
for ds,ppath,npath in sets:
 p=pd.read_csv(ppath)
 rates={'SwinV2 MV':float((p.p_swinv2_mv_stage1_mean3>=0.3336713338891664).mean()),'Proposed':float((p.p_proposed_stage1>=0.4220639541745186).mean())}
 if npath is not None:
  n=pd.read_csv(npath);rates['New-2']=float((n.p_new2_stage1>=0.42719353238741553).mean())
 else:
  mx=find('MAXVIT_APTOS_PREDICTIONS.csv',('evaluation_external_aptos_20261024',));sv=find('SWINV2_APTOS_PREDICTIONS.csv',('evaluation_external_aptos_20261024',));a=pd.read_csv(mx);b=pd.read_csv(sv);rates['New-2']=float(((.5*a.p_stage1_mean3+.5*b.p_stage1_mean3)>=0.42719353238741553).mean())
 for cond in ['batch1','official']:
  mx=ms('maxvit_sv',cond);sv=ms('swinv2_sv',cond);mv=ms('swinv2_mv',cond)
  add(rows,ds,cond,'New-2',rates['New-2'],mx+sv,mx+sv)
  add(rows,ds,cond,'SwinV2 MV',rates['SwinV2 MV'],mv,mv)
  add(rows,ds,cond,'Proposed',rates['Proposed'],mx+mv,mx+mv)
df=pd.DataFrame(rows);df.to_csv(OUT/'REAL_CASCADE_COST_BY_DATASET.csv',index=False);print(df.to_string(index=False))
