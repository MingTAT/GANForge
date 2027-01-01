"""Recreate the two runs frame by frame, then perturb one setting at a time.
The small-data test cycles through the same 4096 example positions per epoch.
The narrow input uses the same 100-wide layer with 98 coordinates set to 0.
"""
import argparse, json, time, pathlib
import torch
from torch import nn
from dataset import load
from replay import models, pixels

BASE=dict(lr=.0002,batch=64,beta=.5,scaled=True,width=100,updates=1,count=4096)
CHANGES={'legacy':dict(batch=32,beta=.9,scaled=False),'aligned':{},
         'range':dict(scaled=False),'batch':dict(batch=32),'beta':dict(beta=.9),
         'hot':dict(lr=.005),'fastD':dict(updates=3),'few':dict(count=8),'narrow':dict(width=2),
         'single':dict(count=1)}

def capture(mode,output):
    cfg={**BASE, **CHANGES[mode]}
    torch.set_num_threads(1)
    torch.manual_seed(2023)
    x,_,test,_=load(4096)
    x=x.flatten(1)
    probe=torch.Generator().manual_seed(476)
    torch.randn(128,100,generator=probe)
    real_cards=test[torch.randperm(len(test),generator=probe)[:128]].flatten(1)
    g,d=models()
    if cfg["scaled"]:
        real_cards=real_cards*2-1
        x=x*2-1
    def noise(n,gen=None):
        z=torch.randn(n,100,generator=gen)
        z[:,cfg['width']:]=0
        return z
    fixed=noise(32,torch.Generator().manual_seed(726))
    # Additional discriminator draws do not perturb the main RNG.
    extra=torch.Generator().manual_seed(1531)
    optg,optd=[torch.optim.Adam(m.parameters(),lr=cfg['lr'],betas=(cfg['beta'],.999)) for m in (g,d)]
    bce=nn.BCELoss()
    records=[]
    elapsed=0
    for epoch in range(101 if mode in ('legacy','aligned') else 31):
        metrics=[]
        if epoch:
            t=time.perf_counter()
            for idx in torch.randperm(4096).split(cfg['batch']):
                real=x[idx%cfg['count']]; batch=len(idx)
                ones=torch.ones(batch,1)
                ds=[]
                for j in range(cfg['updates']):
                    optd.zero_grad(set_to_none=True)
                    with torch.no_grad():fake=g(noise(batch,extra if j else None))
                    dl=bce(d(real),ones)+bce(d(fake),1-ones)
                    dl.backward();optd.step()
                    ds.append(dl.item())
                d.requires_grad_(False)
                optg.zero_grad(set_to_none=True)
                gl=bce(d(g(noise(batch))),ones)
                gl.backward();optg.step()
                d.requires_grad_(True)
                metrics.append([sum(ds)/len(ds),gl.item()])
            elapsed+=time.perf_counter()-t
        with torch.no_grad():
            sample=g(fixed)
            assert sample.isfinite().all()
            loss=torch.tensor(metrics).mean(0).tolist() if epoch else [None,None]
            record={'samples':pixels(sample),'loss':loss,'sec':round(elapsed,3),
                    'real':d(real_cards).flatten().tolist(),'fake':d(sample).flatten().tolist()}
            records.append(record)
        if epoch in (0,1,2,5,10,20,30,50,75,100):
            print(mode,epoch,loss,round(elapsed,2),flush=True)
            dest=pathlib.Path(output)
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(config=cfg,epochs=records),separators=(',',':'),allow_nan=False))
            tmp.replace(dest)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('setting',choices=CHANGES.keys())
    ap.add_argument('output',type=pathlib.Path)
    args=ap.parse_args()
    if args.output.exists():ap.error('Provide a new output file')
    capture(args.setting,args.output)
