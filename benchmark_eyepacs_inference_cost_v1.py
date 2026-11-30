from pathlib import Path
import argparse,json,platform,time,statistics,subprocess
import numpy as np,pandas as pd,torch,timm
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis_inference_cost_v1'
MODELS={
 'maxvit_sv':dict(name='maxvit_base_tf_384.in21k_ft_in1k',size=384,views=1,official_batch=8),
 'swinv2_sv':dict(name='swinv2_base_window12to16_192to256.ms_in22k_ft_in1k',size=256,views=1,official_batch=16),
 'swinv2_mv':dict(name='swinv2_base_window12to16_192to256.ms_in22k_ft_in1k',size=256,views=5,official_batch=4),
}
def pct(x,q):return float(np.percentile(np.asarray(x,float),q))
def stats(ms,b):return dict(mean_ms=float(np.mean(ms)),sd_ms=float(np.std(ms,ddof=1)),median_ms=float(np.median(ms)),p95_ms=pct(ms,95),per_image_ms=float(np.mean(ms)/b),throughput_img_s=float(b/(np.mean(ms)/1000)))
def gpu_name():return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA'
def bench(key,batch,warmup,iters):
 c=MODELS[key];torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();
 m=timm.create_model(c['name'],pretrained=False,num_classes=1,drop_path_rate=.2).cuda().eval()
 params=sum(p.numel() for p in m.parameters());trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)
 # MV implementation uses one shared backbone over B*5 then equal feature/logit mean; cost-equivalent for forward profiling.
 x=torch.randn(batch*c['views'],3,c['size'],c['size'],device='cuda')
 def run():
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
   y=m(x)
   if c['views']>1:y=y.reshape(batch,c['views'],-1).mean(1)
  return y
 for _ in range(warmup):run()
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[]
 for _ in range(iters):
  a=torch.cuda.Event(True);z=torch.cuda.Event(True);a.record();run();z.record();torch.cuda.synchronize();times.append(a.elapsed_time(z))
 peak_alloc=torch.cuda.max_memory_allocated()/2**20;peak_reserved=torch.cuda.max_memory_reserved()/2**20
 # Torch profiler FLOPs, best-effort. Report as profiled operator FLOPs, not guaranteed complete.
 flops=None
 try:
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],with_flops=True) as prof:run();torch.cuda.synchronize()
  flops=sum(e.flops for e in prof.key_averages() if getattr(e,'flops',0))/batch
 except Exception:pass
 r=dict(model_key=key,timm_name=c['name'],input_size=c['size'],views=c['views'],batch=batch,precision='bf16',parameters=params,trainable_parameters=trainable,peak_allocated_mib=peak_alloc,peak_reserved_mib=peak_reserved,profiled_flops_per_image=flops,**stats(times,batch))
 del m,x;torch.cuda.empty_cache();return r
def derive(df):
 # one checkpoint per stage is the deployable cost; 3-seed ensemble costs 3x only if all seed checkpoints are run online.
 by={(r.model_key,int(r.batch)):r for _,r in df.iterrows()};rows=[]
 for batch_label,b in [('batch1',1),('official',None)]:
  def get(k):return by[(k,1 if b==1 else MODELS[k]['official_batch'])]
  mx,sv,mv=get('maxvit_sv'),get('swinv2_sv'),get('swinv2_mv')
  comps=[('MaxViT SV Two-Stage',2*mx.per_image_ms,2*mx.profiled_flops_per_image if pd.notna(mx.profiled_flops_per_image) else None),('SwinV2 SV Two-Stage',2*sv.per_image_ms,2*sv.profiled_flops_per_image if pd.notna(sv.profiled_flops_per_image) else None),('SwinV2 MV Two-Stage',2*mv.per_image_ms,2*mv.profiled_flops_per_image if pd.notna(mv.profiled_flops_per_image) else None),('New-2 worst-case',2*mx.per_image_ms+2*sv.per_image_ms,None),('Proposed worst-case',2*mx.per_image_ms+2*mv.per_image_ms,None)]
  for n,lat,fl in comps:rows.append(dict(condition=batch_label,configuration=n,worst_case_ms_per_image=lat,throughput_equivalent_img_s=1000/lat,profiled_flops_per_image=fl))
 return pd.DataFrame(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--warmup',type=int,default=30);ap.add_argument('--iters',type=int,default=100);a=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required')
 OUT.mkdir(exist_ok=True);rows=[]
 for k,c in MODELS.items():
  for b in [1,c['official_batch']]:
   print('[BENCH]',k,'batch',b,flush=True);rows.append(bench(k,b,a.warmup,a.iters))
 df=pd.DataFrame(rows);df.to_csv(OUT/'MODEL_FORWARD_COST.csv',index=False);derive(df).to_csv(OUT/'CONFIGURATION_WORST_CASE_COST.csv',index=False)
 meta={'decision':'PASS','gpu':gpu_name(),'pytorch':torch.__version__,'timm':timm.__version__,'python':platform.python_version(),'warmup':a.warmup,'iters':a.iters,'notes':['GPU forward only; excludes decoding, resize, cache I/O and DataLoader.','SwinV2 MV uses Bx5 shared-backbone forward and equal mean.','Two-Stage worst-case runs Stage 1 and Stage 2 for every image.','Real-cascade cost must use dataset-specific Stage 1 pass rate.','Three-seed online ensemble cost is 3x each stage if all seed checkpoints are executed; the primary table reports one-checkpoint architecture cost.']}
 (OUT/'BENCHMARK_AUDIT.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');(OUT/'RUN_COMPLETE.json').write_text(json.dumps({'PASS':True,'output':str(OUT)},indent=2));print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
