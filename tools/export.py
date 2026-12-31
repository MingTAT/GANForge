"""Export actual inference tensors. Never fit the recognizer to synthetic samples."""
import torch,json,sys
from torch import nn
from dataset import load,ROOT
from replay import archive,b64,pixels,models
from pathlib import Path

def recognizer(x,y,tx,ty):
    torch.manual_seed(99)
    m=nn.Sequential(nn.Linear(784,128),nn.ReLU(),nn.Linear(128,10))
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    for _ in range(6):
        for i in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            nn.functional.cross_entropy(m(x[i]),y[i]).backward()
            opt.step()
    with torch.no_grad():
        print("Real test accuracy",float((m(tx).argmax(1)==ty).float().mean()))
    return m.eval()
def packed(m):
    parts=[]
    for layer in m:
        if not isinstance(layer, nn.Linear):continue
        w=layer.weight.detach()
        scale=w.abs().amax(1).clamp_min(1e-8)/127
        parts.append({'w':b64((w/scale[:,None]).round().clamp(-127,127).to(torch.int8)),
                      'bias':b64(layer.bias),'scale':b64(scale)})
    return parts
def probe(m,d,x,real01,seed):
    rng=torch.Generator().manual_seed(seed)
    z=torch.randn(128,100,generator=rng)
    arr=m(z)
    real=x[torch.randperm(len(x),generator=rng)[:128]]
    def judge(a):
        return [round(v,7) for v in d(a).flatten().tolist()]
    return {'fake':pixels(arr),'real':pixels(real*2-1),'scoreFake':judge(arr),
            'scoreReal':judge(real if real01 else real*2-1)}
def main():
    torch.set_num_threads(1)
    x,y,tx,ty=load(20000)
    x,tx=x.flatten(1),tx.flatten(1)
    reg=recognizer(x,y,tx,ty)
    with torch.no_grad():
        torch.manual_seed(3351)
        z=torch.randn(5000,100)
        g,d=archive()
        def render(g,d,real01):
            samples=g(z)
            p=reg(samples.clamp(0,1) if real01 else (samples+1)/2).softmax(dim=1)
            # Rank only the 10 explicitly labelled, curated anchors. The timeline and challenge are blind.
            anchors=p.argmax(0)
            print('top',p.max(0).values,'mean',(samples.mean()+1)/2)
            challenge=probe(g,d,tx,real01,476)
            print('real hits',sum(s>=.5 for s in challenge['scoreReal']),'fake hits',sum(s<.5 for s in challenge['scoreFake']))
            return {'anchors':b64(z[anchors]), 'strength':p.max(0).values.tolist(),
                    'bank':challenge,'generator':packed(g),'reference':pixels(g(z[anchors]))}
        a=render(g,d,True)
        dest=ROOT/'docs'
        def save(file,key,val):
            (dest/file).write_text("window."+key+"="+json.dumps(val,separators=(',',':'),allow_nan=False)+";\n")
        save("archive.js","ORIGINAL",a)
        if len(sys.argv)==1:return
        runs={}
        for file in sys.argv[1:]:
            v=torch.load(file,weights_only=True,map_location="cpu")
            g,d=models()
            g.load_state_dict(v['state']);d.load_state_dict(v['critic'])
            print(v['mode'],v['epoch'])
            runs[v['mode']]=v['snapshots']
            if v['mode']=='aligned':
                save("new.js","ALIGNED",render(g,d,False))
        save("timeline.js","TRAINING",runs)
if __name__=='__main__':main()
