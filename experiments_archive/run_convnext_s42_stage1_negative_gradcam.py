from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import timm
from torchvision import transforms

MEAN=(0.485,0.456,0.406)
STD=(0.229,0.224,0.225)


def sha256(path: Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def build_model():
    return timm.create_model('convnextv2_base.fcmae_ft_in22k_in1k_384', pretrained=False, num_classes=1)


def load_model(ckpt_path: Path, device):
    model=build_model()
    ckpt=torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state=ckpt['model'] if isinstance(ckpt,dict) and 'model' in ckpt else ckpt
    missing, unexpected=model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f'Checkpoint mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}')
    model.to(device).eval()
    return model, ckpt


def target_layer(model):
    # ConvNeXt V2 final depthwise convolution. Fallback selects last Conv2d.
    try:
        return model.stages[-1].blocks[-1].conv_dw
    except Exception:
        convs=[m for m in model.modules() if isinstance(m,nn.Conv2d)]
        if not convs: raise RuntimeError('No Conv2d layer found')
        return convs[-1]


class GradCAM:
    def __init__(self, model, layer):
        self.model=model; self.activations=None; self.gradients=None
        self.h1=layer.register_forward_hook(self._forward)
        self.h2=layer.register_full_backward_hook(self._backward)
    def _forward(self,m,i,o): self.activations=o.detach()
    def _backward(self,m,gi,go): self.gradients=go[0].detach()
    def __call__(self,x,target_sign=1.0):
        self.model.zero_grad(set_to_none=True)
        logit=self.model(x).reshape(-1)[0]
        (target_sign*logit).backward()
        a=self.activations; g=self.gradients
        w=g.mean(dim=(2,3),keepdim=True)
        cam=torch.relu((w*a).sum(dim=1,keepdim=True))
        cam=torch.nn.functional.interpolate(cam,size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0]
        cam=cam-cam.min(); cam=cam/(cam.max()+1e-8)
        return float(torch.sigmoid(logit).item()), cam.cpu().numpy()
    def close(self): self.h1.remove(); self.h2.remove()


def load_image(path: Path):
    img=Image.open(path).convert('RGB').resize((384,384))
    tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    return img, tf(img).unsqueeze(0)


def overlay(img, cam, alpha=.42):
    arr=np.asarray(img).astype(np.float32)/255.
    heat=plt.get_cmap('jet')(cam)[...,:3]
    return np.clip((1-alpha)*arr+alpha*heat,0,1)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--image-root', required=True)
    ap.add_argument('--direct-ckpt', required=True)
    ap.add_argument('--stage1-ckpt', required=True)
    ap.add_argument('--stage2-ckpt', required=True)
    ap.add_argument('--cases', default='CONVNEXT_S42_STAGE1_NEGATIVE_GRADCAM_CASES.csv')
    ap.add_argument('--output', default='gradcam_convnext_s42_stage1_negative')
    args=ap.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image_root=Path(args.image_root); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    specs={'Direct':Path(args.direct_ckpt),'Stage1':Path(args.stage1_ckpt),'Stage2':Path(args.stage2_ckpt)}
    models={}; cams={}; audit={'device':str(device),'checkpoints':{}}
    for name,p in specs.items():
        model,ck=load_model(p,device); models[name]=model; cams[name]=GradCAM(model,target_layer(model))
        audit['checkpoints'][name]={'path':str(p.resolve()),'sha256':sha256(p),'epoch':ck.get('epoch') if isinstance(ck,dict) else None}
    cases=pd.read_csv(args.cases); records=[]
    for _,r in cases.iterrows():
        path=image_root/(str(r.image_name)+'.png')
        if not path.exists():
            alt=Path(str(r.image_path))
            path=alt if alt.exists() else path
        if not path.exists():
            records.append({'image_name':r.image_name,'status':'MISSING'}); continue
        img,x=load_image(path); x=x.to(device)
        probs={}; heat={}
        for name in models:
            probs[name],heat[name]=cams[name](x,target_sign=(-1.0 if name=='Stage1' else 1.0))
        fig,ax=plt.subplots(1,4,figsize=(16,4))
        ax[0].imshow(img);ax[0].set_title(f"Original | G{int(r.dr_grade)}")
        for j,name in enumerate(['Direct','Stage1','Stage2'],1):
            ax[j].imshow(overlay(img,heat[name])); label=('Stage1 NEG target' if name=='Stage1' else name); ax[j].set_title(f'{label} p={probs[name]:.4f}')
        for a in ax:a.axis('off')
        fig.suptitle(f'{r.stratum} | {r.image_name}',fontsize=10)
        fig.tight_layout(); dst=out/f'{r.stratum}__{r.image_name}.png';fig.savefig(dst,dpi=180,bbox_inches='tight');plt.close(fig)
        records.append({'stratum':r.stratum,'image_name':r.image_name,'dr_grade':int(r.dr_grade),'path':str(path),'direct_prob_recomputed':probs['Direct'],'stage1_prob_recomputed':probs['Stage1'],'stage2_prob_recomputed':probs['Stage2'],'direct_prob_csv':r.p_direct,'stage1_prob_csv':r.p_stage1,'stage2_prob_csv':r.p_stage2,'status':'OK'})
    for c in cams.values(): c.close()
    pd.DataFrame(records).to_csv(out/'stage1_negative_gradcam_manifest.csv',index=False)
    Path(out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(f'Completed: {out.resolve()}')

if __name__=='__main__': main()
