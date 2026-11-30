from __future__ import annotations
import hashlib, importlib.util, json, os, platform, shutil, subprocess, sys
from pathlib import Path
import torch

def run(cmd):
    try:return {'ok':True,'output':subprocess.check_output(cmd,text=True,stderr=subprocess.STDOUT).strip()}
    except Exception as e:return {'ok':False,'output':repr(e)}

def module(name):
    spec=importlib.util.find_spec(name)
    return {'available':spec is not None,'origin':getattr(spec,'origin',None) if spec else None}

def main():
    root=Path.cwd(); out=root/'vmamba_native_prerequisite_audit_v1';out.mkdir(exist_ok=True)
    lock=root/'VMAMBA_OFFICIAL_AUDIT_LOCK_V1.json'
    result={
      'audit':'VMAMBA_NATIVE_PREREQUISITES_V1',
      'non_destructive':True,
      'platform':platform.platform(),
      'python':sys.version,
      'torch':torch.__version__,
      'cuda_runtime':torch.version.cuda,
      'cuda_available':torch.cuda.is_available(),
      'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
      'compute_capability':list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
      'nvcc':run(['nvcc','--version']),
      'nvidia_smi':run(['nvidia-smi','--query-gpu=name,driver_version,memory.total,compute_cap','--format=csv,noheader']),
      'git':run(['git','--version']),
      'cmake':run(['cmake','--version']),
      'ninja':run(['ninja','--version']),
      'where_cl':run(['where','cl']),
      'wsl_status':run(['wsl','--status']),
      'wsl_list':run(['wsl','-l','-v']),
      'modules':{x:module(x) for x in ['mamba_ssm','selective_scan_cuda','selective_scan_cuda_core','selective_scan_cuda_oflex','triton','timm','einops']},
      'paths':{
        'cuda_path':os.environ.get('CUDA_PATH'),
        'vsinstall':os.environ.get('VSINSTALLDIR'),
        'fundus_env':os.environ.get('CONDA_DEFAULT_ENV')
      }
    }
    blockers=[]
    if platform.system()!='Windows': blockers.append('NOT_WINDOWS_NATIVE')
    if not result['cuda_available']: blockers.append('CUDA_NOT_AVAILABLE')
    if not result['nvcc']['ok']: blockers.append('NVCC_NOT_FOUND')
    if not result['git']['ok']: blockers.append('GIT_NOT_FOUND')
    if not result['modules']['mamba_ssm']['available']: blockers.append('MAMBA_SSM_NOT_INSTALLED')
    selective=any(result['modules'][x]['available'] for x in ['selective_scan_cuda','selective_scan_cuda_core','selective_scan_cuda_oflex'])
    if not selective: blockers.append('SELECTIVE_SCAN_EXTENSION_NOT_INSTALLED')
    result['native_import_ready']=len([x for x in blockers if x in ['CUDA_NOT_AVAILABLE','MAMBA_SSM_NOT_INSTALLED','SELECTIVE_SCAN_EXTENSION_NOT_INSTALLED']])==0
    result['recommended_next_step']='RUN_OFFICIAL_NATIVE_SMOKE' if result['native_import_ready'] else ('USE_WSL2_SEPARATE_ENV' if result['wsl_status']['ok'] else 'CREATE_WSL2_OR_SEPARATE_LINUX_ENV')
    result['blockers']=blockers
    if lock.exists(): result['lock_sha256']=hashlib.sha256(lock.read_bytes()).hexdigest()
    (out/'VMAMBA_NATIVE_PREREQUISITE_AUDIT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
