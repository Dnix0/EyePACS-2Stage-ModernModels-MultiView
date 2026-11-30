from pathlib import Path
import json, os, platform, subprocess, sys, time, traceback
import torch
import timm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_swinv2_next_model_prerequisites_v1'
OUT.mkdir(exist_ok=True)
PREFERRED=[
 'swinv2_base_window12to16_192to256.ms_in22k_ft_in1k',
 'swinv2_base_window12_192.ms_in22k_ft_in1k',
 'swinv2_base_window8_256.ms_in1k',
 'swinv2_small_window16_256.ms_in1k',
 'swinv2_tiny_window16_256.ms_in1k',
]

def main():
 r={'protocol':'SWINV2_NEXT_MODEL_PREREQUISITE_AUDIT_V1','python':sys.version,'platform':platform.platform(),'torch':{'version':torch.__version__,'cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available()},'timm':timm.__version__,'preferred':PREFERRED,'available_pretrained':[],'selected':None,'smoke':{},'decision':'FAIL'}
 try:
  models=timm.list_models('swinv2*',pretrained=True)
  r['available_pretrained']=models
  selected=next((m for m in PREFERRED if m in models),None)
  if selected is None:
   base=[m for m in models if 'base' in m]
   selected=base[0] if base else (models[0] if models else None)
  if selected is None: raise RuntimeError('No pretrained SwinV2 model is available in installed timm')
  r['selected']=selected
  t0=time.time(); model=timm.create_model(selected,pretrained=True,num_classes=1); r['download_and_create_sec']=time.time()-t0
  cfg=timm.data.resolve_model_data_config(model); r['data_config']=cfg
  r['parameter_count']=sum(p.numel() for p in model.parameters()); r['trainable_parameter_count']=sum(p.numel() for p in model.parameters() if p.requires_grad)
  device='cuda' if torch.cuda.is_available() else 'cpu'; model=model.to(device).train()
  size=cfg.get('input_size',(3,256,256)); x=torch.randn(2,*size,device=device); y=torch.tensor([[0.],[1.]],device=device)
  opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.05); opt.zero_grad(set_to_none=True)
  if device=='cuda': torch.cuda.reset_peak_memory_stats()
  with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
   logits=model(x); loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)
  loss.backward(); opt.step()
  r['smoke']={'device':device,'input_shape':list(x.shape),'logits_shape':list(logits.shape),'loss':float(loss.detach()),'loss_finite':bool(torch.isfinite(loss)),'gradients_finite':all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),'peak_allocated_gb':torch.cuda.max_memory_allocated()/1024**3 if device=='cuda' else None}
  r['decision']='PASS_TO_SWInv2_SEED42_PROTOCOL_AUDIT'
 except Exception as e:
  r['fatal_error']=repr(e); r['traceback']=traceback.format_exc()
 finally:
  p=OUT/'SWINV2_NEXT_MODEL_PREREQUISITE_AUDIT.json'; p.write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(r,indent=2,ensure_ascii=False)); print('OUTPUT=',OUT)
if __name__=='__main__': main()
