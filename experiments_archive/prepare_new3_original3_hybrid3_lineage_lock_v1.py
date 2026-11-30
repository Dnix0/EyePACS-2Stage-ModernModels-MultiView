from pathlib import Path
import csv, json, re, traceback

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT/'analysis_new3_lineage_validation_input_audit_v1'/'NEW3_LINEAGE_AND_VALIDATION_INPUT_AUDIT.json'
OUT=ROOT/'analysis_new3_original3_hybrid3_lineage_lock_v1';OUT.mkdir(exist_ok=True)

ROLES={
 'maxvit':'NEW_MAXVIT',
 'convnext':'NEW_CONVNEXT',
 'swinv2':'NEW_SWINV2',
 'densenet121':'LEGACY_DENSENET121',
 'efficientnetb3':'LEGACY_EFFICIENTNETB3',
 'resnet50':'LEGACY_RESNET50',
 'original3':'ORIGINAL3_ENSEMBLE',
}

def rank(path,role):
 s=path.lower();score=0;why=[]
 rules=[
  ('3seed',35),('3_seed',35),('meanprob',30),('mean_prob',30),('mean_probability',30),
  ('locked',25),('final_lock',25),('best_f1',18),('validation_predictions',18),('predictions',12),
  ('official',10),('reference',8),('seed42',3),('s42',3),
 ]
 for k,v in rules:
  if k in s:score+=v;why.append(k)
 if role.startswith('NEW_') and 'validation' in s:score+=10
 if role=='ORIGINAL3_ENSEMBLE' and ('final_lock' in s or 'locked_validation_reference' in s):score+=40
 for bad in ['audit','history','metrics','threshold_curve','reliability','grade_summary','aligned_','complementarity','candidate_ranking','backup']:
  if bad in s:score-=25;why.append('-'+bad)
 ext=Path(path).suffix.lower()
 score += {'.csv':8,'.npz':7,'.json':1}.get(ext,0)
 return score,','.join(why)

def main():
 rep={'protocol':'NEW3_ORIGINAL3_HYBRID3_LINEAGE_LOCK_PREP_V1','decision':'FAIL','internal_content_read':False,'external_content_read':False,'blockers':[],'selection_policy':{
  'primary_new3':['NEW_MAXVIT','NEW_CONVNEXT','NEW_SWINV2'],
  'primary_new3_rule':'equal probability; each member uses its locked seed aggregation and Validation-derived operating rule',
  'fallback_trigger':'New-3 fails to improve Original-3 on Internal F1/AUROC or degrades Grade2, patient Recall, or unilateral-positive safety beyond the prespecified tolerance',
  'fallback_legacy_selection':'choose exactly one Original-3 single member using locked Internal single-model results and correction/harm against the fixed modern pair; no unrestricted subset search',
  'hybrid3_A':['NEW_MAXVIT','NEW_CONVNEXT','LEGACY_BEST_ONE'],
  'hybrid3_B_conditional':['NEW_MAXVIT','NEW_SWINV2','LEGACY_BEST_ONE'],
  'hybrid3_B_gate':'evaluate only if the chosen legacy model is redundant with ConvNeXt or Hybrid-3A fails the safety gate',
  'weights':'equal probability only',
  'internal_retuning':False,
 }}
 try:
  if not AUDIT.exists():raise FileNotFoundError(AUDIT)
  a=json.loads(AUDIT.read_text(encoding='utf-8'))
  rows=[]
  for model,summary in a.get('model_summary',{}).items():
   if model not in ROLES:continue
   role=ROLES[model]
   for split_key,label in [('validation','VALIDATION'),('internal_protected','INTERNAL_PROTECTED'),('unknown','UNKNOWN')]:
    for p in summary.get(split_key,[]):
     sc,why=rank(p,role);rows.append({'role':role,'model_key':model,'split_role':label,'score':sc,'path':p,'why':why})
  rows.sort(key=lambda r:(r['role'],r['split_role'],-r['score'],r['path']))
  with (OUT/'NEW3_LINEAGE_CANDIDATE_RANKING.csv').open('w',newline='',encoding='utf-8-sig') as f:
   w=csv.DictWriter(f,fieldnames=['role','model_key','split_role','score','path','why']);w.writeheader();w.writerows(rows)
  selected={}
  for role in sorted(set(r['role'] for r in rows)):
   vals=[r for r in rows if r['role']==role and r['split_role']=='VALIDATION']
   if not vals:continue
   vals.sort(key=lambda r:-r['score']);top=vals[0];amb=[v for v in vals[1:] if v['score']>=top['score']-5]
   selected[role]={'validation_path':top['path'],'score':top['score'],'ambiguous_near_top':[x['path'] for x in amb]}
   if amb:rep['blockers'].append(f'{role}: multiple near-top Validation candidates require review')
  # Internal is deliberately not auto-selected if more than one candidate exists.
  for role in list(selected):
   vals=[r for r in rows if r['role']==role and r['split_role']=='INTERNAL_PROTECTED']
   selected[role]['internal_candidates']=[x['path'] for x in sorted(vals,key=lambda r:-r['score'])]
  rep['selected_validation_shortlist']=selected
  for needed in ['NEW_MAXVIT','NEW_CONVNEXT','NEW_SWINV2','LEGACY_DENSENET121','LEGACY_EFFICIENTNETB3','LEGACY_RESNET50','ORIGINAL3_ENSEMBLE']:
   if needed not in selected:rep['blockers'].append(f'Missing official Validation candidate for {needed}')
  rep['decision']='PASS_TO_MANUAL_HASH_LOCK_AND_INTERNAL_PLAN' if not rep['blockers'] else 'REVIEW_SHORTLIST_BEFORE_LOCK'
 except Exception as e:
  rep['fatal_error']=repr(e);rep['traceback']=traceback.format_exc()
 (OUT/'NEW3_ORIGINAL3_HYBRID3_LINEAGE_LOCK_PREP.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(rep,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':main()
