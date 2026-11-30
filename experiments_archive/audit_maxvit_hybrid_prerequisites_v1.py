from pathlib import Path
import json, time, traceback, platform, hashlib
import torch, timm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_maxvit_hybrid_prerequisites_v1'; OUT.mkdir(exist_ok=True)
RESULT=OUT/'MAXVIT_HYBRID_PREREQUISITE_AUDIT.json'
# Prefer a Base model near ConvNeXt/SwinV2 scale, then official TF ports, then practical timm variants.
PREFERRED=[
 'maxvit_base_tf_224.in21k_ft_in1k',
 'maxvit_base_tf_384.in21k_ft_in1k',
 'maxvit_base_tf_224.in1k',
 'maxvit_small_tf_224.in1k',
 'maxvit_tiny_tf_224.in1k',
 'maxvit_tiny_tf_384.in1k',
 'maxvit_rmlp_base_rw_224.sw_in12k_ft_in1k',
 'maxxvit_rmlp_base_rw_224.sw_in12k_ft_in1k',
]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 r={'protocol':'MAXVIT_HYBRID_PREREQUISITE_AUDIT_V1','decision':'FAIL','data_access':{'train':False,'validation':False,'internal':False,'external':False}}
 try:
  avail=sorted(timm.list_models('*maxvit*',pretrained=True)+timm.list_models('*maxxvit*',pretrained=True))
  avail=list(dict.fromkeys(avail)); r['available_pretrained_models']=avail
  chosen=next((m for m in PREFERRED if m in avail),None)
  if chosen is None:
   # favor 224/256 and base/small/tiny, exclude 512 where possible
   ranked=sorted(avail,key=lambda m:(('base' not in m),('224' not in m and '256' not in m),('small' not in m),('tiny' not in m),('512' in m),m))
   chosen=ranked[0] if ranked else None
  if chosen is None:raise RuntimeError('No pretrained MaxViT/MaxxViT model found in installed timm')
  r['selected_model']=chosen
  r['environment']={'python':platform.python_version(),'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'timm':timm.__version__,'cuda_available':torch.cuda.is_available()}
  if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
  r['gpu']={'name':torch.cuda.get_device_name(0),'capability':list(torch.cuda.get_device_capability(0)),'vram_gb':torch.cuda.get_device_properties(0).total_memory/1024**3,'arch_list':torch.cuda.get_arch_list()}
  t0=time.time(); model=timm.create_model(chosen,pretrained=True,num_classes=1).cuda(); model.train()
  cfg=timm.data.resolve_model_data_config(model); r['data_config']=cfg
  size=cfg.get('input_size',(3,224,224)); h,w=int(size[-2]),int(size[-1])
  params=sum(p.numel() for p in model.parameters()); trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
  r['model']={'class':model.__class__.__name__,'parameters':params,'trainable_parameters':trainable,'input_hw':[h,w]}
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
  x=torch.randn(2,3,h,w,device='cuda');y=torch.tensor([[0.],[1.]],device='cuda')
  opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.05);opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=model(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),y)
  loss.backward();grads=[p.grad for p in model.parameters() if p.grad is not None]
  finite=bool(torch.isfinite(loss).item() and all(torch.isfinite(g).all().item() for g in grads));opt.step();torch.cuda.synchronize()
  r['smoke_test']={'input_shape':list(x.shape),'output_shape':list(z.shape),'loss':float(loss),'loss_finite':bool(torch.isfinite(loss).item()),'gradients_finite':finite,'gradient_tensors':len(grads),'peak_allocated_gb':torch.cuda.max_memory_allocated()/1024**3,'peak_reserved_gb':torch.cuda.max_memory_reserved()/1024**3,'seconds':time.time()-t0}
  if list(z.shape)!=[2,1] or not finite:raise RuntimeError('BF16 training smoke test failed')
  r['decision']='PASS_TO_MAXVIT_BATCH_WORKERS_AUDIT'
 except Exception as e:
  r['fatal_error']=repr(e);r['traceback']=traceback.format_exc()
 finally:
  RESULT.write_text(json.dumps(r,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(r,indent=2,ensure_ascii=False));print('OUTPUT=',OUT)
if __name__=='__main__':main()
