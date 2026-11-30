from pathlib import Path
import hashlib, json, traceback

M=Path(r'C:\Users\User\code\EyePACS_2Stage_ModernModels_MultiView')
L=Path(r'C:\Users\User\code\Diabetic_Retinopathy_Ensemble_PatientDefB')
OUT=M/'analysis_exact_new3_original3_lineages_v2'; OUT.mkdir(parents=True,exist_ok=True)

CANDIDATES={
 'MAXVIT_VALIDATION':[M/'analysis_maxvit_base384_3seed_meanprob_validation_v1/MAXVIT_BASE384_3SEED_MEANPROB_VALIDATION.csv'],
 'MAXVIT_INTERNAL':[],
 'CONVNEXT_VALIDATION':[M/'analysis_convnext_joint_b8w2_3seed_validation_v3/CONVNEXT_JOINT_B8W2_3SEED_MEAN_VALIDATION.csv'],
 'CONVNEXT_INTERNAL':[M/'analysis_convnext_joint_b8w2_3seed_internal_locked_v1/CONVNEXT_JOINT_B8W2_3SEED_MEAN_INTERNAL_LOCKED.csv'],
 'SWINV2_VALIDATION':[M/'outputs_swinv2_base_direct_s42_b16w2_v1/best_f1_validation_predictions.csv'],
 'SWINV2_INTERNAL':[M/'evaluation_swinv2_base_s42_locked_internal_v1/swinv2_base_s42_locked_internal_predictions.csv'],
 'DENSENET121_VALIDATION':[L/'analysis/densenet121_nofrequency_3seed_mean/densenet121_nofrequency_best_f1_3seed_mean_val.npz'],
 'DENSENET121_INTERNAL':[L/'analysis/locked_original3_internal_test_once/densenet121_best_f1_3seed_mean_internal_test.npz'],
 'EFFICIENTNETB3_VALIDATION':[L/'analysis/efficientnet_b3_3seed_mean/efficientnet_b3_best_f1_3seed_mean_val.npz'],
 'EFFICIENTNETB3_INTERNAL':[L/'analysis/efficientnet_b3_3seed_mean/efficientnet_b3_best_f1_3seed_mean_internal_test.npz'],
 'RESNET50_VALIDATION':[L/'analysis/resnet50_3seed_mean/resnet50_best_f1_3seed_mean_val.npz'],
 'RESNET50_INTERNAL':[L/'analysis/resnet50_3seed_mean/resnet50_best_f1_3seed_mean_internal_test.npz'],
 'ORIGINAL3_VALIDATION':[L/'analysis/balanced_original3_final_lock/balanced_original3_locked_validation_reference.npz'],
 'ORIGINAL3_INTERNAL':[L/'analysis/locked_original3_internal_test_once/locked_original3_best_f1_3seed_mean_internal_test.npz'],
 'ORIGINAL3_FINAL_LOCK':[L/'analysis/balanced_original3_final_lock/BALANCED_ORIGINAL3_FINAL_LOCK.json']
}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()

def main():
 r={'protocol':'EXACT_NEW3_ORIGINAL3_LINEAGES_V2','decision':'FAIL','protected_contents_read':False,'entries':{},'blockers':[],'notes':[
  'ConvNeXt is explicitly Joint Ordinal 3-seed, not Direct recovery.',
  'SwinV2 is the locked Seed42 lineage; it is not yet a 3-seed final system.',
  'MaxViT Internal is intentionally absent and must be newly inferred after all other lineages pass.',
  'Legacy entries are Direct 3-seed means from the Original-3 lineage, not Stage1 or Stage2.'
 ]}
 try:
  for role,ps in CANDIDATES.items():
   arr=[]
   for p in ps:
    e={'path':str(p),'exists':p.exists()}
    if p.exists(): e.update(size_bytes=p.stat().st_size,sha256=sha(p))
    arr.append(e)
   r['entries'][role]=arr
   if role!='MAXVIT_INTERNAL' and (not arr or not all(x['exists'] for x in arr)):r['blockers'].append(role)
  r['decision']='PASS_TO_MAXVIT_INTERNAL_AND_LOCKED_COMPARISON_BUILD' if not r['blockers'] else 'REVIEW_MISSING_EXACT_PATHS'
 except Exception as e:
  r['fatal_error']=repr(e);r['traceback']=traceback.format_exc()
 (OUT/'EXACT_NEW3_ORIGINAL3_LINEAGES_V2.json').write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(r,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':main()
