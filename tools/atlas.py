"""Two unscreened 768-point projections, with audited nearest training images."""
import subprocess,tempfile,json
from pathlib import Path
import numpy as np
import torch
from dataset import ROOT,read
from replay import b64
from nearest import nearest

def export():
    torch.set_num_threads(1)
    z=torch.randn(768,100,generator=torch.Generator().manual_seed(808))
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        z.numpy().tofile(p/'z')
        subprocess.run(['node',Path(__file__).with_name('cloud.cjs'),p/'z',p/'y'],check=True)
        images=np.fromfile(p/'y',np.uint8).reshape(2,len(z),784)
    tx,ty=read('train','x'),read('train','y')
    u,s,_=torch.linalg.svd(z.double()-z.double().mean(0),full_matrices=False)
    result=dict(vectors=b64(z),latent=(u[:,:2]*s[:2]).float().tolist(),
                retained=(s[:2]**2).sum().item()/s.square().sum().item(),sets=[])
    for im,n in zip(images,[60000,4096]):
        ids=nearest(im,tx[:n])
        pool,refs=np.unique(ids,return_inverse=True)
        inp=torch.from_numpy(im)
        f=inp.double()
        centered=f-f.mean(0)
        left,s,_=torch.linalg.svd(centered,full_matrices=False)
        xy=left[:,:2]*s[:2]
        thumb=inp.reshape(-1,14,2,14,2).float().mean((2,4)).round().byte()
        result['sets'].append(dict(n=n,xy=xy.float().tolist(),
             explained=(s[:2]**2).sum().item()/s.square().sum().item(),
             refs=refs.tolist(),ids=pool.tolist(),labels=ty[pool].tolist(),
             nearby=b64(tx[pool]),thumbs=b64(thumb)))
        print('Atlas',n,len(pool),result['sets'][-1]['explained'],flush=True)
    (ROOT/'docs'/'cloud.js').write_text('window.CLOUD='+json.dumps(result,separators=(',',':'))+';\n')

if __name__=='__main__':export()
