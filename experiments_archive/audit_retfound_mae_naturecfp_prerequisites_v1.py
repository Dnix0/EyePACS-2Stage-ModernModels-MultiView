from __future__ import annotations
import json, hashlib, os, platform, shutil, subprocess, sys, traceback
from pathlib import Path
from datetime import datetime, timezone

PROJECT=Path(__file__).resolve().parent
REPO=PROJECT/'third_party'/'RETFound_official'
OUT=PROJECT/'analysis_retfound_mae_naturecfp_prerequisite_audit_v1'
URL='https://github.com/rmaphoh/RETFound.git'
HF_REPO='YukunZhou/RETFound_mae_natureCFP'

def run(cmd,cwd=None,check=False):
    p=subprocess.run(cmd,cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,shell=isinstance(cmd,str))
    if check and p.returncode: raise RuntimeError(p.stdout)
    return {'cmd':cmd if isinstance(cmd,str) else ' '.join(cmd),'returncode':p.returncode,'output':p.stdout[-12000:]}

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    OUT.mkdir(exist_ok=True); audit={'protocol':'RETFOUND_MAE_NATURECFP_PREREQUISITE_AUDIT_V1','timestamp_utc':datetime.now(timezone.utc).isoformat(),'official_repo':URL,'hf_checkpoint_repo':HF_REPO,'actions':[],'checks':{},'decision':'REVIEW'}
    try:
        git=shutil.which('git'); audit['checks']['git_executable']=git
        if not git: raise RuntimeError('git executable not found')
        REPO.parent.mkdir(exist_ok=True)
        if not REPO.exists(): audit['actions'].append(run([git,'clone','--depth','1',URL,str(REPO)],check=True))
        else: audit['actions'].append(run([git,'fetch','origin','main','--depth','1'],cwd=REPO)); audit['actions'].append(run([git,'checkout','main'],cwd=REPO))
        audit['checks']['commit']=run([git,'rev-parse','HEAD'],cwd=REPO,check=True)['output'].strip()
        audit['checks']['remote']=run([git,'remote','get-url','origin'],cwd=REPO,check=True)['output'].strip()
        status=run([git,'status','--porcelain'],cwd=REPO,check=True)['output'].strip(); audit['checks']['working_tree_clean']=(status==''); audit['checks']['working_tree_status']=status
        for name in ['README.md','LICENSE','requirements.txt','models_vit.py','main_finetune.py','engine_finetune.py','train.sh']:
            p=REPO/name; audit['checks'][name]={'exists':p.exists(),'sha256':sha256(p) if p.exists() else None}
        license_text=(REPO/'LICENSE').read_text(encoding='utf-8',errors='ignore') if (REPO/'LICENSE').exists() else ''
        audit['checks']['license_first_lines']='\n'.join(license_text.splitlines()[:12])
        audit['checks']['python']={'version':sys.version,'executable':sys.executable,'platform':platform.platform()}
        try:
            import torch
            audit['checks']['torch']={'version':torch.__version__,'cuda_version':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'bf16_supported':bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())}
            if torch.cuda.is_available():
                prop=torch.cuda.get_device_properties(0); audit['checks']['gpu']={'name':prop.name,'total_vram_gb':prop.total_memory/1024**3,'capability':list(torch.cuda.get_device_capability(0))}
        except Exception as e:audit['checks']['torch_error']=repr(e)
        for mod in ['timm','torchvision','pandas','sklearn','huggingface_hub']:
            try:
                m=__import__(mod); audit['checks']['packages_'+mod]=getattr(m,'__version__','installed')
            except Exception as e:audit['checks']['packages_'+mod]='MISSING: '+repr(e)
        audit['checks']['hf_token_present']=bool(os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN'))
        try:
            from huggingface_hub import HfApi
            info=HfApi().model_info(HF_REPO,token=os.environ.get('HF_TOKEN') or None)
            audit['checks']['hf_access']={'success':True,'model_id':info.modelId,'sha':getattr(info,'sha',None),'private':getattr(info,'private',None),'gated':getattr(info,'gated',None),'siblings':[x.rfilename for x in info.siblings]}
        except Exception as e:audit['checks']['hf_access']={'success':False,'error':repr(e),'action':'Request access on Hugging Face, then run huggingface-cli login or set HF_TOKEN.'}
        rv=(REPO/'models_vit.py').read_text(encoding='utf-8',errors='ignore')
        audit['checks']['model_factory_symbols']={k:(k in rv) for k in ['RETFound_mae','RETFound_dinov2','Dinov2','Dinov3']}
        readme=(REPO/'README.md').read_text(encoding='utf-8',errors='ignore')
        audit['checks']['naturecfp_named_in_readme']='RETFound_mae_natureCFP' in readme
        blockers=[]
        if not audit['checks'].get('working_tree_clean'):blockers.append('official repository working tree is not clean')
        if not all(audit['checks'][x]['exists'] for x in ['README.md','LICENSE','requirements.txt','models_vit.py','main_finetune.py']):blockers.append('official repository files missing')
        if not audit['checks'].get('torch',{}).get('cuda_available'):blockers.append('CUDA unavailable')
        if not audit['checks']['hf_access']['success']:blockers.append('Hugging Face checkpoint access not verified')
        audit['blockers']=blockers; audit['decision']='PASS_TO_WEIGHT_DOWNLOAD_AUDIT' if not blockers else 'CONDITIONAL_PASS_FIX_BLOCKERS'
    except Exception as e:
        audit['decision']='FAIL'; audit['fatal_error']=repr(e); audit['traceback']=traceback.format_exc()
    (OUT/'RETFOUND_MAE_NATURECFP_PREREQUISITE_AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2)); print('OUTPUT=',OUT)
if __name__=='__main__':main()
