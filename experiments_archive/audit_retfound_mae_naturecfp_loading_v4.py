import os, sys, json, time, hashlib, traceback, gc
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
REPO = ROOT / 'third_party' / 'RETFound_official'
CKPT = ROOT / 'pretrained_weights' / 'RETFound_mae_natureCFP' / 'RETFound_mae_natureCFP.pth'
OUT = ROOT / 'analysis_retfound_mae_naturecfp_loading_audit_v4'
OUT.mkdir(exist_ok=True)


def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''): h.update(b)
    return h.hexdigest()


def finite(x):
    return bool(torch.isfinite(x).all().item())


def main():
    audit={'protocol':'RETFOUND_MAE_NATURECFP_LOADING_AUDIT_V4','repo':str(REPO),'checkpoint':str(CKPT),'checks':{},'batch_tests':[]}
    try:
        if not REPO.exists(): raise FileNotFoundError(REPO)
        if not CKPT.exists(): raise FileNotFoundError(CKPT)
        sys.path.insert(0,str(REPO))
        import models_vit
        from util.pos_embed import interpolate_pos_embed

        audit['checks']['checkpoint_sha256']=sha256(CKPT)
        audit['checks']['torch']={'version':torch.__version__,'cuda':torch.version.cuda,'arch_list':torch.cuda.get_arch_list()}
        audit['checks']['gpu']={'name':torch.cuda.get_device_name(0),'capability':list(torch.cuda.get_device_capability(0)),'vram_gb':torch.cuda.get_device_properties(0).total_memory/1024**3}

        ck=torch.load(CKPT,map_location='cpu',weights_only=False)
        state=dict(ck['model'])
        audit['checks']['pretrain_epoch']=ck.get('epoch')
        audit['checks']['pretrain_args']=vars(ck['args']) if hasattr(ck.get('args'),'__dict__') else str(ck.get('args'))
        audit['checks']['source_state_keys']=len(state)

        # Official downstream classifier form used by main_finetune.py.
        factory_name='RETFound_mae'
        if factory_name not in models_vit.__dict__: raise AttributeError(f'Missing official factory: {factory_name}; available={[k for k in models_vit.__dict__ if not k.startswith(chr(95))]}')
        model=models_vit.__dict__[factory_name](img_size=224,num_classes=1,drop_path_rate=0.2,global_pool=True)
        audit['checks']['factory_name']=factory_name
        audit['checks']['model_class']=model.__class__.__name__
        audit['checks']['parameter_count']=sum(p.numel() for p in model.parameters())
        audit['checks']['trainable_parameter_count']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        audit['checks']['head_in_features']=int(model.head.in_features)
        audit['checks']['head_out_features']=int(model.head.out_features)

        decoder_prefixes=('mask_token','decoder_')
        excluded=[k for k in list(state) if k.startswith(decoder_prefixes)]
        enc={k:v for k,v in state.items() if not k.startswith(decoder_prefixes)}
        for k in ['head.weight','head.bias']:
            if k in enc and enc[k].shape != model.state_dict()[k].shape: enc.pop(k)
        interpolate_pos_embed(model,enc)
        msg=model.load_state_dict(enc,strict=False)
        missing=list(msg.missing_keys); unexpected=list(msg.unexpected_keys)
        audit['checks']['excluded_decoder_keys_n']=len(excluded)
        audit['checks']['encoder_candidate_keys_n']=len(enc)
        audit['checks']['missing_keys']=missing
        audit['checks']['unexpected_keys']=unexpected
        allowed_missing={'fc_norm.weight','fc_norm.bias','head.weight','head.bias'}
        allowed_unexpected={'norm.weight','norm.bias'}
        audit['checks']['allowed_missing_only']=all(k in allowed_missing for k in missing)
        audit['checks']['allowed_unexpected_only']=all(k in allowed_unexpected for k in unexpected)
        audit['checks']['encoder_unexpected_zero']=(len(unexpected)==0)
        audit['checks']['global_pool_transition_expected']=(set(missing)==allowed_missing and set(unexpected)==allowed_unexpected)
        loaded_numel=sum(model.state_dict()[k].numel() for k in enc if k in model.state_dict() and model.state_dict()[k].shape==enc[k].shape)
        nonhead_numel=sum(v.numel() for k,v in model.state_dict().items() if not k.startswith('head.'))
        audit['checks']['nonhead_loaded_numel']=loaded_numel
        audit['checks']['nonhead_total_numel']=nonhead_numel
        audit['checks']['nonhead_loaded_ratio']=loaded_numel/nonhead_numel

        # timm 1.0.30 passes new attn_mask/is_causal kwargs from base forward, while
        # RETFound's custom forward_features has the legacy one-argument signature.
        # Use an instance-level compatibility forward equivalent to the legacy timm path.
        import types
        def retfound_compat_forward(self,x):
            features=self.forward_features(x)
            # Current timm can preserve a singleton token dimension for this legacy custom ViT.
            # Convert [B,1,D] to [B,D] before the binary head.
            if features.ndim==3:
                if features.shape[1]==1:
                    features=features[:,0,:]
                else:
                    features=features.mean(dim=1)
            logits=self.head(features)
            if logits.ndim==1:
                logits=logits.unsqueeze(-1)
            return logits
        model.forward=types.MethodType(retfound_compat_forward,model)
        audit['checks']['compatibility_forward']='legacy forward_features + singleton-token normalization + head; required for current timm API'

        # FP32 CPU shape check, then real BF16 CUDA forward/backward + AdamW step.
        model.eval()
        with torch.no_grad():
            out=model(torch.randn(1,3,224,224))
        audit['checks']['cpu_forward_shape']=list(out.shape)
        del out

        device=torch.device('cuda')
        model=model.to(device)
        criterion=nn.BCEWithLogitsLoss()
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=0.05)
        for bs in [1,2,4]:
            rec={'batch_size':bs}
            try:
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                model.train(); optimizer.zero_grad(set_to_none=True)
                x=torch.randn(bs,3,224,224,device=device)
                y=torch.randint(0,2,(bs,1),device=device,dtype=torch.float32)
                torch.cuda.synchronize(); t=time.perf_counter()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(x); loss=criterion(logits,y)
                loss.backward()
                grad_ok=all(p.grad is None or finite(p.grad) for p in model.parameters())
                optimizer.step(); torch.cuda.synchronize()
                rec.update(status='PASS',seconds=time.perf_counter()-t,loss=float(loss.item()),logits_shape=list(logits.shape),loss_finite=finite(loss),gradients_finite=grad_ok,peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3)
                del x,y,logits,loss
            except torch.cuda.OutOfMemoryError as e:
                rec.update(status='OOM',error=str(e),peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3)
                optimizer.zero_grad(set_to_none=True); torch.cuda.empty_cache()
            except Exception as e:
                rec.update(status='ERROR',error=repr(e),traceback=traceback.format_exc())
            audit['batch_tests'].append(rec)

        passes=[r['batch_size'] for r in audit['batch_tests'] if r['status']=='PASS']
        loading_ok=audit['checks']['allowed_missing_only'] and audit['checks']['allowed_unexpected_only'] and audit['checks']['nonhead_loaded_ratio']>0.999
        audit['decision']='PASS_TO_TRAINING_PROTOCOL_AUDIT' if loading_ok and passes else 'CONDITIONAL_FIX_BLOCKERS'
        audit['recommended_max_tested_batch']=max(passes) if passes else None
        audit['blockers']=[]
        if not loading_ok: audit['blockers'].append('encoder_loading_mismatch')
        if not passes: audit['blockers'].append('no_successful_bf16_training_step')
    except Exception as e:
        audit['decision']='FAIL'; audit['fatal_error']=repr(e); audit['traceback']=traceback.format_exc()
    out=OUT/'RETFOUND_MAE_NATURECFP_LOADING_AUDIT_V4.json'
    out.write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(audit,indent=2,ensure_ascii=False)); print('OUTPUT=',OUT)

if __name__=='__main__': main()
