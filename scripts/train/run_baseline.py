from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'src'))
from eyepacs2stage.manifest import ManifestTable
from eyepacs2stage.dataset import EyePACSTaskDataset
from eyepacs2stage.transforms import build_transforms
from eyepacs2stage.models import build_model
from eyepacs2stage.reproducibility import set_global_seed,seed_worker
from eyepacs2stage.trainer import fit_validation_only
from eyepacs2stage.sampling import EpochRandomSampler
def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
 return h.hexdigest()
def commit():
 try:return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
 except Exception:return 'NO_GIT_COMMIT'

def _apply_modern5_numerical_policy(model_name: str) -> None:
    # MODERN5_NUMERICAL_POLICY_V1_FIXED
    if model_name in {"deit3_base_384", "maxvit_tiny_384"} and torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--model',choices=['densenet121','resnet50','efficientnet_b3','convnextv2_base','deit3_base_384','swinv2_base_384','maxvit_tiny_384','visionlstm2_tiny_384'],default='densenet121')
 p.add_argument('--task',choices=['direct','stage1','stage2'],required=True)
 p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=1)
 p.add_argument('--batch-size',type=int,default=4); p.add_argument('--workers',type=int,default=4)
 p.add_argument('--lr',type=float,default=5e-5); p.add_argument('--patience',type=int,default=10)
 p.add_argument('--manifest',default=str(ROOT/'data/manifests/manifest_patient_splits_cached384_exact_png_2stage_v1.csv'))
 p.add_argument('--path-root',default=None)
 p.add_argument('--output-root',default=str(ROOT/'outputs'))
 p.add_argument('--resume',default=None); p.add_argument('--no-pretrained',action='store_true'); p.add_argument('--no-amp',action='store_true')
 p.add_argument('--smoke-train-rows',type=int,default=0); p.add_argument('--smoke-val-rows',type=int,default=0)
 p.add_argument('--stop-after-epoch',type=int,default=None)
 args=p.parse_args(); set_global_seed(args.seed)
 _apply_modern5_numerical_policy(args.model)

 train_t,val_t=build_transforms(384)
 train_table=ManifestTable(args.manifest,args.task,'train'); val_table=ManifestTable(args.manifest,args.task,'val')
 train_ds=EyePACSTaskDataset(train_table,train_t,path_override_root=args.path_root,verify_paths=False)
 val_ds=EyePACSTaskDataset(val_table,val_t,path_override_root=args.path_root,verify_paths=False)
 if args.smoke_train_rows: train_ds=Subset(train_ds,range(min(args.smoke_train_rows,len(train_ds))))
 if args.smoke_val_rows: val_ds=Subset(val_ds,range(min(args.smoke_val_rows,len(val_ds))))
 train_generator=torch.Generator(); train_generator.manual_seed(args.seed)
 val_generator=torch.Generator(); val_generator.manual_seed(args.seed+100000)
 train_sampler=EpochRandomSampler(train_ds,args.seed)
 common=dict(batch_size=args.batch_size,num_workers=args.workers,pin_memory=torch.cuda.is_available(),worker_init_fn=seed_worker,persistent_workers=False)
 train_loader=DataLoader(train_ds,sampler=train_sampler,generator=train_generator,**common)
 val_loader=DataLoader(val_ds,shuffle=False,generator=val_generator,**common)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=build_model(args.model,pretrained=not args.no_pretrained).to(device)
 run_dir=Path(args.output_root)/f"{args.model}_{args.task}_S{args.seed}"
 config={'model':args.model,'task':args.task,'seed':args.seed,'epochs':args.epochs,'batch_size':args.batch_size,'workers':args.workers,'learning_rate':args.lr,'weight_decay':1e-4,'patience':args.patience,'amp':not args.no_amp,'image_size':384,'loss':'BCEWithLogitsLoss','protected_split_access':False,'manifest':str(args.manifest)}
 lineage={'manifest_sha256':sha256(args.manifest),'code_commit':commit()}
 run_dir.mkdir(parents=True,exist_ok=True); (run_dir/'config_locked.json').write_text(json.dumps(config,indent=2),encoding='utf-8'); (run_dir/'lineage.json').write_text(json.dumps(lineage,indent=2),encoding='utf-8')
 result=fit_validation_only(model=model,train_loader=train_loader,val_loader=val_loader,device=device,run_dir=run_dir,config=config,lineage=lineage,resume_path=args.resume,stop_after_epoch=args.stop_after_epoch)
 status='INTENTIONALLY_STOPPED' if args.stop_after_epoch is not None and result['last_epoch'] < args.epochs-1 else 'PASS'
 (run_dir/'RUN_COMPLETE.json').write_text(json.dumps({'decision':status,'result':result},indent=2),encoding='utf-8')
 print(json.dumps({'run_dir':str(run_dir),'result':result},indent=2))
if __name__=='__main__':main()
