"""Compute exact nearest MNIST images for every labelled browser interpolation."""
import argparse
import json
from base64 import b64encode
from pathlib import Path
import numpy as np
import torch
from dataset import ROOT, read


def nearest(queries, train):
    # All operands and partial sums are integers smaller than 2**53. Using
    # float64 retains exact squared pixel distances including ties.
    q = torch.from_numpy(queries).double()
    t = train.flatten(1).double()
    t_norm = t.square().sum(dim=1)
    # -2*x*y plus row norms. Split to avoid materialising the entire matrix.
    best = []
    for block in q.split(160):
        d2 = torch.addmm(t_norm, block, t.T, alpha=-2)
        idx = d2.argmin(dim=1)
        best.extend(idx.tolist())
    return np.asarray(best, dtype=np.int32)


def audit(path):
    torch.set_num_threads(2)
    q = np.fromfile(path, dtype=np.uint8).reshape(2, 10100, 784)
    train, labels = read('train', 'x'), read('train', 'y')
    result = []
    for inputs, count in zip(q, (60000, 4096)):
        unique, full = np.unique(inputs, axis=0, return_inverse=True)
        winners = nearest(unique, train[:count])[full.reshape(-1)]
        pool, refs = np.unique(winners, return_inverse=True)
        print(f'{count}: {len(unique)} distinct queries, {len(pool)} neighbours', flush=True)
        ids = pool.tolist()
        assert len(ids) < 65536
        result.append(dict(count=count, ids=ids, labels=labels[ids].tolist(),
                           refs=b64encode(refs.astype('<u2').tobytes()).decode('ascii'),
                           images=b64encode(train[ids].numpy().tobytes()).decode('ascii')))
    output = 'window.NEAREST=' + json.dumps(result, separators=(',', ':')) + ';\n'
    (ROOT/'docs'/'nearest.js').write_text(output)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('probes', type=Path)
    audit(p.parse_args().probes)
