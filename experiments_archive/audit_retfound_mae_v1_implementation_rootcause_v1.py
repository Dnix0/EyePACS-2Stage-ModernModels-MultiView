from __future__ import annotations
import ast, csv, hashlib, inspect, json, os, re, sys, traceback
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT=Path(__file__).resolve().parent
REPO=ROOT/'third_party'/'RETFound_official'
CKPT=ROOT/'pretrained_weights'/'RETFound_mae_natureCFP'/'RETFound_mae_natureCFP.pth'
OUT=ROOT/'analysis_retfound_mae_v1_implementation_rootcause_v1'
OUT.mkdir(exist_ok=True)
RUNNER_CANDIDATES=[
 ROOT/'run_retfound_mae_naturecfp_direct_s42_b16w2_v1.py',
 *ROOT.glob('run_retfound*direct*s42*.py')]
PRED=ROOT/'outputs_retfound_mae_naturecfp_direct_s42_b16w2_v1'/'best_f1_validation_predictions.csv'
RUNCOMP=ROOT/'outputs_retfound_mae_naturecfp_direct_s42_b16w2_v1'/'RUN_COMPLETE.json'
HISTORY=ROOT/'outputs_retfound_mae_naturecfp_direct_s42_b16w2_v1'/'history.json'

def sha256(p:Path):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()

def tensor_summary(x):
 return {'shape':list(x.shape),'dtype':str(x.dtype),'finite':bool(torch.isfinite(x).all()),'mean':float(x.float().mean()),'std':float(x.float().std())}

def main():
 report={'protocol':'RETFOUND_MAE_V1_IMPLEMENTATION_ROOTCAUSE_AUDIT_V1','checks':{},'blockers':[],'warnings':[],'data_access':{'train':False,'validation_predictions_only':True,'internal_test':False,'external_holdout':False}}
 try:
  if not REPO.exists(): raise RuntimeError(f'official repo missing: {REPO}')
  if not CKPT.exists(): raise RuntimeError(f'checkpoint missing: {CKPT}')
  runner=next((p for p in RUNNER_CANDIDATES if p.exists()),None)
  if runner is None: raise RuntimeError('RETFound Seed42 runner not found')
  report['checks']['runner']={'path':str(runner),'sha256':sha256(runner)}
  src=runner.read_text(encoding='utf-8',errors='replace')
  # Static protocol checks
  patterns={
   'uses_validation_only': all(x in src for x in ['train','val']),
   'mentions_internal': 'internal_test' in src,
   'mentions_external': 'external_holdout' in src,
   'uses_bf16': 'bfloat16' in src,
   'uses_layer_decay': any(x in src.lower() for x in ['layer_decay','layer-wise','layerwise']),
   'uses_randaugment': 'RandAugment' in src or 'rand-m9' in src.lower() or 'randaugment' in src.lower(),
   'uses_random_erasing': 'RandomErasing' in src or 'random_erasing' in src.lower(),
   'uses_label_smoothing': 'label_smoothing' in src.lower() or 'smoothing' in src.lower(),
   'uses_compatibility_forward': 'forward_features' in src and '.head' in src,
  }
  report['checks']['static_protocol']=patterns
  # Import official model
  sys.path.insert(0,str(REPO))
  import models_vit
  factory=models_vit.__dict__['RETFound_mae']
  ck=torch.load(CKPT,map_location='cpu',weights_only=False)
  state=ck['model']
  filtered={k:v for k,v in state.items() if not (k=='mask_token' or k.startswith('decoder_'))}
  # Reference global-pool model
  model=factory(img_size=224,num_classes=1,drop_path_rate=0.2,global_pool=True)
  msg=model.load_state_dict(filtered,strict=False)
  report['checks']['load']={'checkpoint_sha256':sha256(CKPT),'missing':list(msg.missing_keys),'unexpected':list(msg.unexpected_keys)}
  # Inspect official source signatures and forward methods
  report['checks']['official_api']={
   'forward_features_signature':str(inspect.signature(model.forward_features)),
   'forward_signature':str(inspect.signature(model.forward)),
   'has_forward_head':hasattr(model,'forward_head'),
   'forward_features_source':inspect.getsource(model.forward_features)[:5000],
  }
  # Feature path audit on deterministic synthetic input, no protected data
  torch.manual_seed(7)
  x=torch.randn(2,3,224,224)
  model.eval()
  with torch.no_grad():
   feat=model.forward_features(x)
  paths={}
  paths['forward_features']=tensor_summary(feat)
  # Normalize possible formats explicitly
  if feat.ndim==3:
   cls_feat=feat[:,0]
   patch_mean=feat[:,1:].mean(1) if feat.shape[1]>1 else feat[:,0]
   singleton=feat[:,0] if feat.shape[1]==1 else None
  else:
   cls_feat=feat; patch_mean=feat; singleton=None
  paths['cls_feature']=tensor_summary(cls_feat)
  paths['patch_mean_feature']=tensor_summary(patch_mean)
  # official global-pool intent: mean tokens then fc_norm, where possible
  if hasattr(model,'fc_norm'):
   pooled=model.fc_norm(patch_mean)
  else: pooled=patch_mean
  paths['pooled_fc_norm_feature']=tensor_summary(pooled)
  with torch.no_grad():
   logits_wrapper=model.head(singleton if singleton is not None else (feat[:,0] if feat.ndim==3 else feat))
   logits_official_intent=model.head(pooled)
  paths['compat_wrapper_logits']=tensor_summary(logits_wrapper)
  paths['official_global_pool_logits']=tensor_summary(logits_official_intent)
  paths['logit_max_abs_diff']=float((logits_wrapper.reshape(2,-1)-logits_official_intent.reshape(2,-1)).abs().max())
  report['checks']['feature_paths']=paths
  # norm -> fc_norm mapping sensitivity, audit only
  mapping_possible=('norm.weight' in state and hasattr(model,'fc_norm') and tuple(state['norm.weight'].shape)==tuple(model.fc_norm.weight.shape))
  report['checks']['norm_mapping']={'possible':mapping_possible,'source_norm_shape':list(state['norm.weight'].shape) if 'norm.weight' in state else None,'target_fc_norm_shape':list(model.fc_norm.weight.shape) if hasattr(model,'fc_norm') else None}
  if mapping_possible:
   with torch.no_grad():
    before_w=model.fc_norm.weight.clone(); before_b=model.fc_norm.bias.clone()
    model.fc_norm.weight.copy_(state['norm.weight']); model.fc_norm.bias.copy_(state['norm.bias'])
    mapped=model.head(model.fc_norm(patch_mean))
    model.fc_norm.weight.copy_(before_w); model.fc_norm.bias.copy_(before_b)
   report['checks']['norm_mapping']['mapped_logits']=tensor_summary(mapped)
   report['checks']['norm_mapping']['mapped_vs_new_max_abs_diff']=float((mapped-logits_official_intent).abs().max())
  # Gradient audit with one synthetic BF16 step
  device='cuda' if torch.cuda.is_available() else 'cpu'
  model.train().to(device)
  xb=torch.randn(2,3,224,224,device=device); yb=torch.tensor([[0.],[1.]],device=device)
  opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.05)
  opt.zero_grad(set_to_none=True)
  with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=(device=='cuda')):
   f=model.forward_features(xb)
   if f.ndim==3:
    f=f[:,1:].mean(1) if f.shape[1]>1 else f[:,0]
   if hasattr(model,'fc_norm'): f=model.fc_norm(f)
   logits=model.head(f)
   loss=nn.BCEWithLogitsLoss()(logits,yb)
  loss.backward()
  named=dict(model.named_parameters())
  grad_keys=['patch_embed.proj.weight','blocks.0.attn.qkv.weight','blocks.12.attn.qkv.weight','blocks.23.attn.qkv.weight','fc_norm.weight','head.weight']
  grads={}
  for k in grad_keys:
   q=named.get(k); grads[k]={'exists':q is not None,'grad_exists':q is not None and q.grad is not None,'grad_norm':float(q.grad.float().norm()) if q is not None and q.grad is not None else None,'finite':bool(torch.isfinite(q.grad).all()) if q is not None and q.grad is not None else None}
  report['checks']['gradient_flow']={'loss':float(loss.detach()),'parameters':grads}
  del model,xb,yb,logits,loss,opt
  if torch.cuda.is_available(): torch.cuda.empty_cache()
  # Layer decay audit by parsing optimizer-construction text
  lr_lines=[line.strip() for line in src.splitlines() if any(k in line.lower() for k in ['layer_decay','lr_scale','param_groups_lrd','actual_lr','base_lr'])]
  report['checks']['lr_group_source_lines']=lr_lines[:200]
  # Prediction lineage and metric checks
  if PRED.exists() and RUNCOMP.exists():
   df=pd.read_csv(PRED); rc=json.load(open(RUNCOMP,encoding='utf-8')); t=float(rc['best']['threshold'])
   req=['patient_id','eye','dr_grade','y_true','probability','prediction']; missing=[c for c in req if c not in df]
   if missing: raise RuntimeError(f'prediction columns missing: {missing}')
   calc=(df.probability.to_numpy(float)>=t).astype(int); saved=df.prediction.to_numpy(int)
   report['checks']['prediction_file']={'path':str(PRED),'sha256':sha256(PRED),'n':len(df),'threshold':t,'prediction_mismatch_count':int((calc!=saved).sum()),'manifest_row_nonempty':int(df['manifest_row'].notna().sum()) if 'manifest_row' in df else 0,'image_name_nonempty':int(df['image_name'].notna().sum()) if 'image_name' in df else 0,'image_path_unique':int(df.image_path.nunique()) if 'image_path' in df else None}
   grades=[]
   for g,s in df.groupby('dr_grade'):
    pp=(s.probability.to_numpy()>=t)
    grades.append({'grade':int(g),'n':len(s),'positive_rate':float(pp.mean()),'prob_mean':float(s.probability.mean()),'prob_median':float(s.probability.median())})
   report['checks']['grade_summary']=grades
  # Decision logic
  fp=report['checks']['feature_paths']
  grad_ok=all(v['grad_exists'] and v['finite'] and (v['grad_norm'] or 0)>0 for v in grads.values() if v['exists'])
  path_diff=fp['logit_max_abs_diff']
  if path_diff>1e-6:
   report['blockers'].append('compatibility forward differs from intended global-pool + fc_norm path')
  if not grad_ok: report['blockers'].append('non-finite, zero, or missing gradients in audited layers')
  if report.get('checks',{}).get('prediction_file',{}).get('prediction_mismatch_count',0)>0: report['warnings'].append('saved predictions do not exactly reproduce from serialized probabilities and exact threshold')
  if report.get('checks',{}).get('prediction_file',{}).get('manifest_row_nonempty',1)==0: report['warnings'].append('manifest_row is empty in prediction CSV')
  if report.get('checks',{}).get('prediction_file',{}).get('image_name_nonempty',1)==0: report['warnings'].append('image_name is empty in prediction CSV')
  report['decision']='IMPLEMENTATION_RECOVERY_REQUIRED' if report['blockers'] else 'IMPLEMENTATION_PATH_PASS_REVIEW_AUGMENTATION'
 except Exception as e:
  report['decision']='FAIL'; report['fatal_error']=repr(e); report['traceback']=traceback.format_exc()
 finally:
  out=OUT/'RETFOUND_MAE_V1_IMPLEMENTATION_ROOTCAUSE_AUDIT.json'
  out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
  print(json.dumps(report,indent=2,ensure_ascii=False)); print('OUTPUT=',OUT)

if __name__=='__main__':
 import multiprocessing as mp
 mp.freeze_support(); main()
