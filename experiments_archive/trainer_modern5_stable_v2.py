from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .checkpointing import save_full_checkpoint, load_full_checkpoint
from .metrics import binary_metrics, threshold_by_f1
from .predictions import PredictionBuffer, save_prediction_npz

def _precision_policy(config):
    enabled=bool(config.get('amp',True) and torch.cuda.is_available())
    model=str(config.get('model',''))
    # ConvNeXt V2 FCMAE fine-tuning was unstable with FP16 on this environment.
    dtype=torch.bfloat16 if model=='convnextv2_base' else torch.float16
    use_scaler=bool(enabled and dtype==torch.float16)
    try: scaler=torch.amp.GradScaler('cuda',enabled=use_scaler,init_scale=32768.0)
    except Exception: scaler=torch.cuda.amp.GradScaler(enabled=use_scaler,init_scale=32768.0)
    return enabled,dtype,scaler

def _autocast(enabled,dtype):
    try:return torch.amp.autocast('cuda',enabled=enabled,dtype=dtype)
    except Exception:return torch.cuda.amp.autocast(enabled=enabled,dtype=dtype)

def train_one_epoch(model,loader,criterion,optimizer,device,scaler,amp_enabled,amp_dtype):
    model.train();total=0.0;count=0
    for step,batch in enumerate(loader):
        x=batch['image_tensor'].to(device,non_blocking=True);y=batch['target'].to(device,non_blocking=True).view(-1)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(amp_enabled,amp_dtype):
            logits=model(x).view(-1);loss=criterion(logits,y)
        if not torch.isfinite(logits).all():raise FloatingPointError(f'Non-finite training logits at step {step}')
        if not torch.isfinite(loss):raise FloatingPointError(f'Non-finite training loss at step {step}')
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=5.0)
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True);scaler.update();continue
        scaler.step(optimizer);scaler.update();total+=float(loss.item())*len(y);count+=len(y)
    if count==0:raise FloatingPointError('No finite optimizer step in epoch')
    return total/count

def evaluate(model,loader,criterion,device,amp_enabled,amp_dtype,threshold=None):
    model.eval();total=0.0;count=0;buf=PredictionBuffer()
    with torch.no_grad():
        for step,batch in enumerate(loader):
            x=batch['image_tensor'].to(device,non_blocking=True);y=batch['target'].to(device,non_blocking=True).view(-1)
            with _autocast(amp_enabled,amp_dtype):logits=model(x).view(-1);loss=criterion(logits,y)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):raise FloatingPointError(f'Non-finite validation output at step {step}')
            prob=torch.sigmoid(logits).float().cpu().numpy();meta={k:batch[k] for k in ('patient_id','eye','dr_grade','image_name','image_path','manifest_row')}
            buf.add_batch(y_true=y.cpu().numpy(),y_prob=prob,metadata=meta,threshold=0.5 if threshold is None else threshold);total+=float(loss.item())*len(y);count+=len(y)
    arrays=buf.arrays();chosen=threshold_by_f1(arrays['y_true'],arrays['y_prob']) if threshold is None else float(threshold)
    metrics,pred=binary_metrics(arrays['y_true'],arrays['y_prob'],chosen);arrays['y_pred']=pred;metrics['loss']=total/max(count,1)
    return metrics,arrays

def fit_validation_only(*,model,train_loader,val_loader,device,run_dir,config,lineage,resume_path=None,stop_after_epoch=None):
    run_dir=Path(run_dir);run_dir.mkdir(parents=True,exist_ok=True);criterion=nn.BCEWithLogitsLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(config['learning_rate']),weight_decay=float(config.get('weight_decay',1e-4)))
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=int(config['epochs']))
    amp_enabled,amp_dtype,scaler=_precision_policy(config);config['amp_dtype']='bfloat16' if amp_dtype==torch.bfloat16 else 'float16';config['grad_clip_norm']=5.0
    start_epoch=0;history={'epoch':[],'train_loss':[],'val_loss':[],'val_f1':[],'val_auroc':[],'threshold':[]};best={'val_f1':-1.0,'epoch':-1};early={'counter':0,'patience':int(config.get('patience',10))}
    if resume_path:
        payload=load_full_checkpoint(resume_path,model=model,optimizer=optimizer,scheduler=scheduler,scaler=scaler,map_location=device,expected_lineage=lineage);locked=payload.get('config',{})
        immutable=('model','task','seed','epochs','batch_size','workers','learning_rate','weight_decay','image_size','loss','amp_dtype','grad_clip_norm');mismatch={k:(locked.get(k),config.get(k)) for k in immutable if locked.get(k)!=config.get(k)}
        if mismatch:raise ValueError(f'Resume config mismatch: {mismatch}')
        start_epoch=int(payload['epoch'])+1;history=payload['history'];best=payload['best_metrics'];early=payload['early_stopping']
    for epoch in range(start_epoch,int(config['epochs'])):
        if hasattr(train_loader.sampler,'set_epoch'):train_loader.sampler.set_epoch(epoch)
        if getattr(train_loader,'generator',None) is not None:train_loader.generator.manual_seed(int(config['seed'])+epoch)
        if getattr(val_loader,'generator',None) is not None:val_loader.generator.manual_seed(int(config['seed'])+100000+epoch)
        t0=time.time();tr=train_one_epoch(model,train_loader,criterion,optimizer,device,scaler,amp_enabled,amp_dtype);vm,arrays=evaluate(model,val_loader,criterion,device,amp_enabled,amp_dtype);scheduler.step()
        for k,v in [('epoch',epoch),('train_loss',tr),('val_loss',vm['loss']),('val_f1',vm['f1']),('val_auroc',vm['auroc']),('threshold',vm['threshold'])]:history[k].append(v)
        improved=vm['f1']>best['val_f1']+1e-12
        if improved:
            best={'val_f1':vm['f1'],'val_auroc':vm['auroc'],'threshold':vm['threshold'],'epoch':epoch};early['counter']=0
            save_full_checkpoint(run_dir/'best_f1.pth',model=model,optimizer=optimizer,scheduler=scheduler,scaler=scaler,epoch=epoch,best_metrics=best,early_stopping=early,history=history,config=config,lineage=lineage)
            save_prediction_npz(run_dir/'best_f1_validation_predictions.npz',arrays,metadata={'task':config['task'],'split':'val','model':config['model'],'seed':config['seed'],'threshold':vm['threshold'],'checkpoint':'best_f1'});(run_dir/'best_f1_metrics.json').write_text(json.dumps(vm,indent=2),encoding='utf-8')
        else:early['counter']+=1
        save_full_checkpoint(run_dir/'last.pth',model=model,optimizer=optimizer,scheduler=scheduler,scaler=scaler,epoch=epoch,best_metrics=best,early_stopping=early,history=history,config=config,lineage=lineage);(run_dir/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        print(f"epoch={epoch} train_loss={tr:.6f} val_f1={vm['f1']:.6f} val_auc={vm['auroc']:.6f} t={vm['threshold']:.2f} precision={config['amp_dtype']} sec={time.time()-t0:.1f}",flush=True)
        if stop_after_epoch is not None and epoch>=int(stop_after_epoch):break
        if early['counter']>=early['patience']:break
    return {'best':best,'history':history,'last_epoch':history['epoch'][-1]}
