from pathlib import Path
import argparse, gc, hashlib, json, time
import numpy as np, pandas as pd
from PIL import Image
import torch, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'IDRID_OFFICIAL_TEST_MANIFEST.csv'
SEEDS=[42,1234,2025]
CFG={
'maxvit':dict(name='maxvit_base_tf_384.in21k_ft_in1k',size=384,resize=424,batch=8,workers=4,mean=(.5,.5,.5),std=(.5,.5,.5)),
'swinv2':dict(name='swinv2_base_window12to16_192to256.ms_in22k_ft_in1k',size=256,resize=284,batch=16,workers=2,mean=(.485,.456,.406),std=(.229,.224,.225))}
CK={
'maxvit':{'direct':{42:'outputs_maxvit_base384_direct_s42_b8w4_v1',1234:'outputs_maxvit_base384_direct_s1234_b8w4_v1',2025:'outputs_maxvit_base384_direct_s2025_b8w4_v1'},'stage1':{42:'outputs_maxvit_stage1_s42_oneclick_v1',1234:'outputs_maxvit_stage1_s1234_oneclick_v2_1',2025:'outputs_maxvit_stage1_s2025_oneclick_v2_1'},'stage2':{42:'outputs_maxvit_stage2_s42_oneclick_v1',1234:'outputs_maxvit_stage2_s1234_oneclick_v2_1',2025:'outputs_maxvit_stage2_s2025_oneclick_v2_1'}},
'swinv2':{'direct':{42:'outputs_swinv2_base_direct_s42_b16w2_v1',1234:'outputs_swinv2_base_direct_s1234_b16w2_v1',2025:'outputs_swinv2_base_direct_s2025_b16w2_v1'},'stage1':{42:'outputs_swinv2_stage1_s42_oneclick_v1',1234:'outputs_swinv2_stage1_s1234_oneclick_v2_1',2025:'outputs_swinv2_stage1_s2025_oneclick_v2_1'},'stage2':{42:'outputs_swinv2_stage2_s42_oneclick_v1',1234:'outputs_swinv2_stage2_s1234_oneclick_v2_1',2025:'outputs_swinv2_stage2_s2025_oneclick_v2_1'}}}
TH={'maxvit':dict(direct=.4975006282329559,stage1=.5452351868152618,stage2=.49371708432833356,soft=.5127346391241462),'swinv2':dict(direct=.3266344964504242,stage1=.43634122610092163,stage2=.5540198385715485,soft=.49537373481921065)}

class DS(Dataset):
 def __init__(self,d,tf):self.d=d.reset_index(drop=True);self.tf=tf
 def __len__(self):return len(self.d)
 def __getitem__(self,i):return self.tf(Image.open(self.d.iloc[i].image_path).convert('RGB')),i

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def ece(y,p,n=15):
 e=np.linspace(0,1,n+1);v=0
 for i in range(n):
  m=(p>=e[i])&((p<e[i+1]) if i<n-1 else (p<=e[i+1]))
  if m.any():v+=m.mean()*abs(y[m].mean()-p[m].mean())
 return float(v)
def met(y,p,t):
 y=np.asarray(y,int);p=np.asarray(p,float);z=(p>=t).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,z,labels=[0,1]).ravel())
 return dict(threshold=float(t),n=len(y),accuracy=(tn+tp)/len(y),precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0,specificity=tn/(tn+fp) if tn+fp else 0,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,auroc=float(roc_auc_score(y,p)),auprc=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),nll=float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])),ece15=ece(y,p),tn=tn,fp=fp,fn=fn,tp=tp)
def state(p):
 x=torch.load(p,map_location='cpu',weights_only=False)
 for k in ['model','state_dict','model_state_dict']:
  if isinstance(x,dict) and k in x:return x[k]
 return x
def infer(mk,task,seed,d):
 c=CFG[mk];tf=T.Compose([T.Resize(c['resize'],interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(c['size']),T.ToTensor(),T.Normalize(c['mean'],c['std'])]);dl=DataLoader(DS(d,tf),batch_size=c['batch'],shuffle=False,num_workers=c['workers'],pin_memory=True,persistent_workers=c['workers']>0)
 cp=ROOT/CK[mk][task][seed]/'best_f1.pth';model=timm.create_model(c['name'],pretrained=False,num_classes=1,drop_path_rate=.2).cuda().eval();model.load_state_dict(state(cp));out=np.empty(len(d))
 with torch.inference_mode():
  for x,i in dl:
   with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x.cuda(non_blocking=True))
   out[i.numpy()]=torch.sigmoid(z.float()).cpu().numpy().ravel()
 del model;gc.collect();torch.cuda.empty_cache();return out,cp
def bootstrap(y,p,t,B=5000,seed=20261024):
 rng=np.random.default_rng(seed);y=np.asarray(y);p=np.asarray(p);rows=[]
 for _ in range(B):
  i=rng.integers(0,len(y),len(y));yy=y[i];pp=p[i]
  if len(np.unique(yy))<2:continue
  m=met(yy,pp,t);rows.append([m[k] for k in ['accuracy','precision','recall','specificity','f1','auroc','auprc']])
 a=np.asarray(rows);return {k:[float(x) for x in np.quantile(a[:,j],[.025,.975])] for j,k in enumerate(['accuracy','precision','recall','specificity','f1','auroc','auprc'])}

def main():
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 d=pd.read_csv(MANIFEST);req=['image_id','image_path','dr_grade','direct_target_geq2','stage1_target_geq1','stage2_eligible','stage2_target_geq2'];miss=set(req)-set(d)
 if miss:raise KeyError(sorted(miss))
 bad=~d.image_path.map(lambda x:Path(x).exists())
 if bad.any():d.loc[bad].to_csv(ROOT/'IDRID_MISSING_IMAGES.csv',index=False);raise FileNotFoundError(f'{bad.sum()} missing images')
 if len(d)!=103 or int(d.direct_target_geq2.sum())!=64:raise RuntimeError('IDRiD official test count mismatch')
 out=ROOT/'evaluation_external_idrid_official_test_20261024';out.mkdir(exist_ok=True);audit={'dataset':'IDRiD','subset':'official_test','n':len(d),'positive':int(d.direct_target_geq2.sum()),'manifest':str(MANIFEST),'manifest_sha256':sha(MANIFEST),'patient_level':False,'models':{}};metrics=[];cis=[];grades=[]
 for mk in ['maxvit','swinv2']:
  probs={q:{} for q in ['direct','stage1','stage2']};audit['models'][mk]={'thresholds':TH[mk],'checkpoints':{}}
  for q in probs:
   for s in SEEDS:
    probs[q][s],cp=infer(mk,q,s,d);audit['models'][mk]['checkpoints'][f'{q}_{s}']={'path':str(cp),'sha256':sha(cp)}
  pdm=np.mean([probs['direct'][s] for s in SEEDS],0);p1=np.mean([probs['stage1'][s] for s in SEEDS],0);p2=np.mean([probs['stage2'][s] for s in SEEDS],0);ps=np.mean([probs['stage1'][s]*probs['stage2'][s] for s in SEEDS],0);hard=((p1>=TH[mk]['stage1'])&(p2>=TH[mk]['stage2'])).astype(float)
  pred=d.copy()
  for q in probs:
   for s in SEEDS:pred[f'p_{q}_s{s}']=probs[q][s]
  pred['p_direct_mean3']=pdm;pred['p_stage1_mean3']=p1;pred['p_stage2_mean3']=p2;pred['p_soft_mean_products']=ps;pred['pred_hard_mean3']=hard.astype(int);pred.to_csv(out/f'{mk.upper()}_IDRID_OFFICIAL_TEST_PREDICTIONS.csv',index=False,float_format='%.17g')
  methods=[('direct_mean3',d.direct_target_geq2,pdm,TH[mk]['direct']),('hard_mean3',d.direct_target_geq2,hard,.5),('soft_mean_products',d.direct_target_geq2,ps,TH[mk]['soft'])]
  e=d.stage2_eligible.eq(1);methods.append(('stage2_oracle_mean3',d.loc[e,'stage2_target_geq2'],p2[e],TH[mk]['stage2']))
  for name,y,p,t in methods:
   r=met(y,p,t);r.update(model=mk,method=name,dataset='IDRiD_official_test');metrics.append(r)
   if name!='stage2_oracle_mean3':ci=bootstrap(y,p,t);cis += [dict(model=mk,method=name,metric=k,ci_low=v[0],ci_high=v[1]) for k,v in ci.items()]
  for name,p,t in [('direct_mean3',pdm,TH[mk]['direct']),('hard_mean3',hard,.5),('soft_mean_products',ps,TH[mk]['soft'])]:
   z=p>=t
   for g in range(5):
    m=d.dr_grade.eq(g);grades.append(dict(model=mk,method=name,grade=g,n=int(m.sum()),positive_rate=float(z[m].mean())))
 pd.DataFrame(metrics).to_csv(out/'LOCKED_IDRID_OFFICIAL_TEST_METRICS.csv',index=False);pd.DataFrame(cis).to_csv(out/'IDRID_BOOTSTRAP_95CI.csv',index=False);pd.DataFrame(grades).to_csv(out/'IDRID_GRADEWISE_RESULTS.csv',index=False);(out/'EVALUATION_AUDIT_AND_RESULTS.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');(out/'RUN_COMPLETE.json').write_text(json.dumps({'decision':'PASS','dataset':'IDRiD','subset':'official_test','completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'output':str(out)},indent=2));print(json.dumps({'PASS':True,'output':str(out)},indent=2))
if __name__=='__main__':
 import multiprocessing as mp;mp.freeze_support();main()
