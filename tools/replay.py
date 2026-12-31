"""GANForge 2026 CPU reproduction. The original two .pth files remain read-only."""
import argparse, json, base64, time
import torch
from torch import nn
from dataset import ROOT, load

STEPS=(0,1,2,5,10,20,30,50,75,100)
def models():
    g=nn.Sequential(nn.Linear(100,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),nn.Linear(512,784),nn.Tanh())
    d=nn.Sequential(nn.Linear(784,512),nn.LeakyReLU(.2),nn.Linear(512,256),nn.LeakyReLU(.2),nn.Linear(256,1),nn.Sigmoid())
    return g,d
def archive():
    g,d=models()
    for m,n in [(g,'generator'),(d,'discriminator')]:
        params=torch.load(ROOT/(n+'.pth'),map_location='cpu',weights_only=True)
        m.load_state_dict({k.removeprefix('model.'):v for k,v in params.items()},strict=True)
        m.eval()
    return g,d
def b64(t):
    return base64.b64encode(t.detach().contiguous().numpy().tobytes()).decode('ascii')
def pixels(t):
    return b64(((t+1)*127.5).round().clamp(0,255).byte())
def train(mode,checkpoint,n=4096):
    torch.manual_seed(2023)
    torch.set_num_threads(1)
    x=load(n)[0].flatten(1)
    g,d=models()
    # The archived training script uses [0,1] for the real data but tanh for generated images.
    if mode=='aligned':
        x=x*2-1
    fixed=torch.randn(32,100,generator=torch.Generator().manual_seed(726))
    optg,optd=[torch.optim.Adam(m.parameters(),lr=.0002,betas=(.5,.999) if mode=='aligned' else (.9,.999)) for m in (g,d)]
    size=64 if mode=='aligned' else 32
    slots={};bce=nn.BCELoss(); start=time.time()
    for epoch in range(101):
        metrics=[]
        if epoch:
            for idx in torch.randperm(n).split(size):
                real=x[idx];batch=len(idx)
                ones=torch.ones(batch,1)
                optd.zero_grad(set_to_none=True)
                with torch.no_grad(): fake=g(torch.randn(batch,100))
                dl=bce(d(real),ones)+bce(d(fake),1-ones)
                dl.backward();optd.step()
                d.requires_grad_(False)
                optg.zero_grad(set_to_none=True)
                gl=bce(d(g(torch.randn(batch,100))),ones)
                gl.backward();optg.step()
                d.requires_grad_(True)
                metrics.append([dl.item(),gl.item()])
        if epoch in STEPS:
            with torch.no_grad():
                sample=g(fixed)
                assert sample.isfinite().all()
                m=torch.tensor(metrics).mean(0).tolist() if metrics else [None,None]
                slots[epoch]={'samples':pixels(sample),'loss':m}
                print(mode,epoch,m,round(time.time()-start,1),flush=True)
                torch.save(dict(state=g.state_dict(),critic=d.state_dict(),snapshots=slots,mode=mode,n=n,epoch=epoch),checkpoint)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['aligned','legacy'],default='aligned')
    p.add_argument('--out',required=True)
    p.add_argument('--n',type=int,default=4096)
    args=p.parse_args()
    from pathlib import Path
    if Path(args.out).exists():p.error('Choose a new output path.')
    train(args.mode,args.out,args.n)
