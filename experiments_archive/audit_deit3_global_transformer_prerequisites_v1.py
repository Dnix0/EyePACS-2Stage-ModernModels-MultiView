from pathlib import Path
import json, platform, traceback, time
import torch
import timm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_deit3_global_transformer_prerequisites_v1'; OUT.mkdir(exist_ok=True)
REPORT=OUT/'DEIT3_GLOBAL_TRANSFORMER_PREREQUISITE_AUDIT.json'
PREFERRED=[
 'deit3_base_patch16_224.fb_in22k_ft_in1k',
 'deit3_base_patch16_224.fb_in1k',
 'deit3_medium_patch16_224.fb_in1k',
 'deit3_small_patch16_224.fb_in1k',
]

def main():
 r={'protocol':'DEIT3_GLOBAL_TRANSFORMER_PREREQUISITE_AUDIT_V1','decision':'FAIL','train_access':False,'validation_access':False,'internal_access':False,'external_access':False}
 try:
  r['environment']={'python':platform.python_version(),'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'timm':timm.__version__}
  if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
  all_pre=timm.list_models('*deit3*',pretrained=True)
  r['available_pretrained_deit3']=all_pre
  chosen=next((x for x in PREFERRED if x in all_pre),None)
  if chosen is None:
   base=[x for x in all_pre if 'deit3_base_patch16_224' in x]
   if base: chosen=base[0]
  if chosen is None: raise RuntimeError('No pretrained DeiT III candidate found')
  torch.manual_seed(42); torch.cuda.manual_seed_all(42)
  torch.cuda.reset_peak_memory_stats()
  t0=time.time()
  model=timm.create_model(chosen,pretrained=True,num_classes=1,drop_path_rate=0.2).cuda().train()
  cfg=timm.data.resolve_model_data_config(model)
  params=sum(p.numel() for p in model.parameters()); trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
  x=torch.randn(2,3,int(cfg['input_size'][1]),int(cfg['input_size'][2]),device='cuda')
  y=torch.tensor([[0.],[1.]],device='cuda')
  opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.05)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=model(x); loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),y)
  loss.backward()
  finite_loss=bool(torch.isfinite(loss).item())
  grad_tensors=[p.grad for p in model.parameters() if p.grad is not None]
  finite_grad=bool(grad_tensors and all(torch.isfinite(g).all().item() for g in grad_tensors))
  opt.step(); torch.cuda.synchronize()
  r.update(chosen_model=chosen,model_data_config={k:(list(v) if isinstance(v,tuple) else v) for k,v in cfg.items()},params=params,trainable_params=trainable,output_shape=list(z.shape),loss=float(loss.item()),loss_finite=finite_loss,gradients_finite=finite_grad,peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,smoke_seconds=time.time()-t0)
  if not (finite_loss and finite_grad and list(z.shape)==[2,1]): raise RuntimeError('Numerical smoke test failed')
  r['decision']='PASS_TO_DEIT3_BATCH_WORKERS_AUDIT'
 except Exception as e:
  r['fatal_error']=repr(e);r['traceback']=traceback.format_exc()
 finally:
  REPORT.write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(r,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':main()
