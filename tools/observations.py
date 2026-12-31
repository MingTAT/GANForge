"""Export new classroom experiments from the six recorded training runs."""
import argparse
import json
import time
import statistics
from pathlib import Path
from base64 import b64decode, b64encode

import torch
from torch import nn
from dataset import ROOT, load
from replay import b64, models
from export import packed
from compare import Adversarial, Conditional, Diffusion, VAE, rng, PROBES

OUTPUT = ROOT / 'docs'


def script(name):
    text = (OUTPUT / name).read_text()
    return json.loads(text.split('=', 1)[1].rstrip(';\n'))


def emit(name, var, data):
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
    (OUTPUT / name).write_text(f'window.{var}={payload};\n')


def render(values):
    return (values.clamp(0, 1) * 255).round().byte().flatten(1)


def condensed(model):
    # Fold each frozen BatchNorm1d into the preceding affine operator.
    layers = []
    for i in (0, 3):
        layer, norm = model.net[i:i+2]
        a = norm.weight / (norm.running_var + norm.eps).sqrt()
        merged = nn.Linear(layer.in_features, layer.out_features)
        merged.weight.copy_(layer.weight * a[:, None])
        merged.bias.copy_((layer.bias - norm.running_mean) * a + norm.bias)
        layers.extend([merged, nn.LeakyReLU(0.2)])
    layers.extend([model.net[6], nn.Tanh()])
    folded = nn.Sequential(*layers)
    z = torch.randn(PROBES, 64, generator=rng(1))
    references = []
    for label in range(10):
        labels = torch.full((PROBES,), label)
        values = model.synthesize(z, labels).flatten(1)
        onehot = 4 * nn.functional.one_hot(labels, 10).float()
        pred = folded(torch.cat([z, onehot], 1))
        assert torch.allclose(pred, values, atol=2e-5)
        references.append(b64(render((values + 1) / 2)))
    return dict(layers=packed(folded), noise=b64(z), references=references)


def timing(sample):
    sample()
    durations = []
    for _ in range(7):
        t0=time.process_time_ns()
        sample()
        durations.append((time.process_time_ns()-t0)/1e6)
    return round(statistics.median(durations), 4)


def assess(samples, examples):
    # A resemblance proxy and a diversity metric, both measured in grayscale levels.
    x = samples.double()
    distances = torch.cdist(x, examples, compute_mode='donot_use_mm_for_euclid_dist')
    return dict(rms=round((distances.min(dim=1).values.mean()/28).item(), 3),
                variety=round((torch.pdist(x,p=1).mean()/784).item(), 3))


@torch.no_grad()
def generate(work):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    get=lambda f:torch.load(work/f, map_location='cpu', weights_only=True)
    script_comparison, script_training=script('comparison.js'), script('timeline.js')
    reference=render(load()[2]).double()
    replays={}
    for mode in ['aligned', 'legacy']:
        history = get(mode+'.pt')
        assert history['epoch']==100 and history['n']==4096
        for t, row in history['snapshots'].items():
            assert script_training[mode][str(t)] == row
        replays[mode]=history
    stream={k:h['journey'] for k,h in replays.items()}
    scores={k:h['scores'] for k,h in replays.items()}
    emit('journey.js','JOURNEY',dict(stream=stream,scores=scores))
    z=torch.randn(32,100,generator=torch.Generator().manual_seed(726))[:8]
    g,d=models()
    g.load_state_dict(get('aligned.pt.30'))
    def fc():
        return (g(z)+1)*.5
    def record(name, timing_data, params, sample_fn, ref):
        a=render(sample_fn())
        assert a.shape==(8,784)
        assert a.numpy().tobytes()==ref
        report={**timing_data,'params':params,'ms':timing(sample_fn),**assess(a, reference)}
        print(name, report, flush=True)
        return report
    def count(m):
        return sum(p.numel() for p in m.parameters())
    cost={'aligned':record('aligned', {k:stream['aligned'][30][k] for k in ('cpu','wall')},
                           count(g)+count(d), fc,
                           b64decode(script_training['aligned']['30']['samples'])[:8*784])}
    details = {}
    for name, constructor in [('dcgan',Adversarial), ('vae',VAE), ('conditional',Conditional), ('diffusion',Diffusion)]:
        rec=get(name+'.pt')
        for t, encoded in rec['samples'].items():
            assert script_comparison[name][str(t)]==encoded
        model=constructor()
        model.load_state_dict(rec['state'])
        model.eval()
        cost[name]=record(name,rec['timings'][30],count(model),model.sample,b64decode(rec['samples'][30]))
        if name=='conditional':
            emit('conditional.js','CONDITION',condensed(model))
        if name=='dcgan':
            noise=torch.randn(PROBES,64,generator=rng(1))
            a=model.net[:4](noise)
            b=model.net[4:7](a)
            assert a.shape==(8,32,7,7) and b.shape==(8,16,14,14)
            details['maps']=[]
            for x in (a,b):
                x=x.mean(dim=1)
                x=x/x.amax(dim=(-1,-2),keepdim=True).clamp_min(1e-6)
                x=x.repeat_interleave(28//x.shape[1],dim=1).repeat_interleave(28//x.shape[2],dim=2)
                details['maps'].append(b64(render(x)))
        if name=='vae':
            z=torch.randn(PROBES,16,generator=rng(1))
            t=torch.linspace(0,1,9)[:,None]
            details['paths']=[]
            for i in range(PROBES):
                between=z[i]*(1-t)+z[(i+1)%PROBES]*t
                details['paths'].append(b64(render(model.decoder(between).sigmoid())))
        if name=='diffusion':
            frames=[]
            model.sample(frames)
            assert len(frames)==49
            scans=[b64(render(y)) for y in frames]
            assert scans[-1]==rec['samples'][30]
    emit('evidence.js','EVIDENCE',dict(cost=cost,denoise=scans,**details))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work', type=Path)
    generate(p.parse_args().work)
