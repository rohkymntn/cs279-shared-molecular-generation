# Project extensions to MultiFlow. See STARTER_CODE.md.
import argparse,json,time,random
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from .model import MolecularDiT,Config,loss
from .data import load_records

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True)
 p.add_argument('--steps',type=int,default=1000);p.add_argument('--width',type=int,default=96);p.add_argument('--layers',type=int,default=3)
 p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--no-pair-bias',action='store_true')
 p.add_argument('--seed',type=int,default=7);p.add_argument('--max-seconds',type=int,default=1800);p.add_argument('--lr',type=float,default=3e-4)
 p.add_argument('--coordinate-head',choices=['legacy','directional'],default='directional')
 p.add_argument('--rich-structure',action='store_true');p.add_argument('--geometry-weight',type=float,default=0.)
 p.add_argument('--discrete-completion',type=float,default=1.)
 p.add_argument('--noise-scale',type=float,default=1.);p.add_argument('--align-noise',action='store_true')
 p.add_argument('--prediction-type',choices=['velocity','endpoint'],default='velocity')
 p.add_argument('--categorical-noise',type=float,default=0.);p.add_argument('--recycles',type=int,default=0)
 p.add_argument('--late-fraction',type=float,default=0.);p.add_argument('--init-checkpoint')
 a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
 if not 0<a.discrete_completion<=1:raise ValueError('--discrete-completion must be in (0,1]')
 data=load_records(a.data,a.device);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if (out/'checkpoint.pt').exists():raise FileExistsError('Choose a fresh output directory to preserve the existing experiment')
 cfg=Config(width=a.width,layers=a.layers,pair_bias=not a.no_pair_bias,coordinate_head=a.coordinate_head,rich_structure=a.rich_structure,geometry_weight=a.geometry_weight,discrete_completion=a.discrete_completion,noise_scale=a.noise_scale,align_noise=a.align_noise,prediction_type=a.prediction_type,categorical_noise=a.categorical_noise,recycles=a.recycles);model=MolecularDiT(cfg).to(a.device)
 if a.init_checkpoint:
  cp=torch.load(a.init_checkpoint,map_location=a.device,weights_only=True);model.load_state_dict(cp['model'])
  if cfg.prediction_type=='endpoint' and cp['config'].get('prediction_type','velocity')=='velocity':
   with torch.no_grad():model.coordinate.proj.weight.mul_(.3)
 opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
 metadata={'args':vars(a),'model':asdict(cfg),'parameters':sum(p.numel() for p in model.parameters()),'ids':[e['id'] for e in data],
 'status':'development training; no held-out generalization claim','torch':torch.__version__}
 (out/'config.json').write_text(json.dumps(metadata,indent=2));start=time.monotonic();history=[]
 # A deterministic corruption probe measures progress without changing training RNG.
 def probe():
  state=torch.random.get_rng_state();cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
  torch.manual_seed(1234);model.eval()
  with torch.no_grad(): value=float(np.mean([loss(model,e,.35)[0].item() for e in data[:8]]))
  torch.random.set_rng_state(state)
  if cuda is not None:torch.cuda.set_rng_state_all(cuda)
  model.train();return value
 initial=probe();print(json.dumps({'initial_fixed_probe':initial,'parameters':metadata['parameters']}),flush=True)
 for step in range(1,a.steps+1):
  e=random.choice(data);t=torch.rand((),device=a.device)*.98+.01
  if random.random()<a.late_fraction:t=torch.rand((),device=a.device)*.2+.8
  opt.zero_grad(set_to_none=True)
  total,terms=loss(model,e,t,text='' if random.random()<.1 else None)
  if not torch.isfinite(total):raise RuntimeError('Nonfinite training loss')
  total.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True);opt.step()
  row={'step':step,'loss':total.item(),**terms,'seconds':time.monotonic()-start}
  if step==1 or step%25==0:
   history.append(row);print(json.dumps(row),flush=True)
   with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  if step%250==0:
   torch.save({'model':model.state_dict(),'config':asdict(cfg),'step':step},out/'checkpoint.pt')
  if time.monotonic()-start>a.max_seconds:break
 final=probe();torch.save({'model':model.state_dict(),'config':asdict(cfg),'step':step},out/'checkpoint.pt')
 summary={'steps':step,'seconds':time.monotonic()-start,'initial_fixed_probe':initial,'final_fixed_probe':final,
 'development_records':len(data),'device':a.device,'pair_bias':cfg.pair_bias}
 (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
