"""Package independently replayed probes. Never train inside this exporter."""
from pathlib import Path
import argparse,json,base64
import torch
import numpy as np
from replay import b64
from dataset import ROOT,read
from controlled import CHANGES

DOCS=ROOT/'docs'
def original(name):
    return json.loads((DOCS/(name+'.js')).read_text().split('=',1)[1].strip()[:-1])
def data(rec):
    return torch.from_numpy(np.frombuffer(base64.b64decode(rec['samples']),np.uint8).copy()).reshape(-1,784)
def save(name,key,obj):
    text=json.dumps(obj,separators=(',',':'),allow_nan=False)
    (DOCS/(name+'.js')).write_text('window.'+key+'='+text+';\n')
def packs(folder):
    torch.set_num_threads(1)
    images=read('train','x').flatten(1)
    test=read('t10k','x').flatten(1)
    old=original('timeline')
    history=original('journey')
    trials={}
    scores={}
    for k in CHANGES:
        run=json.loads((folder/(k+'.json')).read_text())
        epochs=run['epochs']; cfg=run['config']
        assert len(epochs)==(101 if k in old else 31)
        if k in old:
            scores[k]=[]
            # All 640 saved frames, plus every probe 03, must match exactly.
            for i,r in enumerate(epochs):
                # Keep the same eight decimal places used by the archived challenge.
                score={name:[round(value,8) for value in r[name]] for name in ['real','fake']}
                scores[k].append(score)
                if str(i) in old[k]:
                    assert score==history['scores'][k][str(i)],(k,i,'discriminator')
                    assert old[k][str(i)]['samples']==r['samples'],(k,i)
                assert history['stream'][k][i]['probe']==b64(data(r)[2]),(k,i)
                assert history['stream'][k][i]['loss']==r['loss'],(k,i)
            for suffix,start in [('a',0),('b',16)]:
                reel=[b64(data(r)[start:start+16]) for r in epochs]
                save(k+suffix,k.upper()+suffix.upper()+'REEL',reel)
        records=[]
        for i,r in enumerate(epochs[:31]):
            raw=data(r)
            # Render all variants on the same black-background scale as MNIST.
            ink=raw if cfg['scaled'] else (raw.short()*2-255).clamp(0,255).byte()
            mad=float(torch.pdist(ink.float(),1).mean()/784)
            train=images[:cfg['count']]
            dist=torch.cdist(ink.float(),train.float(),compute_mode='use_mm_for_euclid_dist')/28
            val,idx=dist.min(dim=1)
            closest=int(val.argmin()); target=int(idx[closest])
            real=np.asarray(r['real']); fake=np.asarray(r['fake'])
            record=dict(samples=b64(ink[:4]),d=[round(x,5) if x is not None else None for x in r['loss']],
                        sec=r['sec'],mad=round(mad,3),nearest=round(float(val.mean()),3),
                        avgReal=round(float(real.mean()),5),avgFake=round(float(fake.mean()),5),
                        accepted=int((fake>=.5).sum()),trueCount=int((real>=.5).sum()))
            if cfg['count']<4096:
                q=ink[closest].float()
                testVal=float(torch.norm(test.float()-q,dim=1).min()/28)
                record['match']=dict(x=closest,y=target,minimum=round(float(val[closest]),3),
                                     query=b64(ink[closest]),other=round(testVal,3))
            records.append(record)
        trials[k]=dict(config=cfg,epochs=records)
        print(k,'min MAD',min((r['mad'],i) for i,r in enumerate(records[1:],1)),
              'min RMSE',min((r['nearest'],i) for i,r in enumerate(records[1:],1)),
              'final',records[-1]['mad'],records[-1]['nearest'],flush=True)
    save('verdicts','VERDICTS',scores)
    save('runs','RUNS',dict(trials=trials,examples=b64(images[:8])))
def extras():
    # Downsample the first 1,024 training digits by non-overlapping 2×2 averages.
    images=read('train','x')[:1024].float().reshape(-1,14,2,14,2).mean((2,4)).round().byte()
    save('practice','PRACTICE',b64(images))
    save('source','SAVEDCODE',(ROOT/'gan.py').read_text().splitlines())
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path,nargs='?')
    args=p.parse_args()
    extras()
    if args.folder:packs(args.folder)
