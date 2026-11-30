from pathlib import Path
import pandas as pd,json
R=Path(__file__).resolve().parent;O=R/'analysis_inference_cost_v1';cost=pd.read_csv(O/'MODEL_FORWARD_COST.csv')
def ms(k,cond):
 b=1 if cond=='batch1' else {'maxvit_sv':8,'swinv2_sv':16,'swinv2_mv':4}[k]
 return float(cost[(cost.model_key==k)&(cost.batch==b)].per_image_ms.iloc[0])
def passrate(path,col,thr):
 d=pd.read_csv(path);return float((d[col]>=thr).mean())
sets=[
 ('Messidor-2',R/'PROPOSED_EQUAL_50_50_MESSIDOR2_LOCKED_PREDICTIONS.csv'),
 ('IDRiD',R/'PROPOSED_EQUAL_50_50_IDRID_OFFICIAL_TEST_LOCKED_PREDICTIONS.csv'),
 ('APTOS',R/'PROPOSED_EQUAL_50_50_APTOS_LOCKED_PREDICTIONS.csv')]
rows=[]
for ds,p in sets:
 if not p.exists():continue
 d=pd.read_csv(p)
 specs=[('SwinV2 MV','swinv2_mv','p_swinv2_mv_stage1_mean3',0.3336713338891664),('Proposed','proposed','p_proposed_stage1',0.4220639541745186)]
 for name,key,col,t in specs:
  r=float((d[col]>=t).mean())
  for cond in ['batch1','official']:
   if key=='swinv2_mv':s1=s2=ms('swinv2_mv',cond)
   else:s1=ms('maxvit_sv',cond)+ms('swinv2_mv',cond);s2=s1
   rows.append(dict(dataset=ds,condition=cond,configuration=name,stage1_pass_rate=r,worst_case_ms=s1+s2,real_cascade_ms=s1+r*s2,savings_pct=100*(1-(s1+r*s2)/(s1+s2))))
pd.DataFrame(rows).to_csv(O/'REAL_CASCADE_COST_BY_DATASET.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
