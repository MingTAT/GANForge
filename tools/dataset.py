"""Read standard MNIST IDX files; do not modify the 2023 archive."""
from pathlib import Path
import struct
import gzip
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(split,kind):
    suffix='images-idx3-ubyte' if kind=='x' else 'labels-idx1-ubyte'
    with gzip.open(ROOT/'data'/'MNIST'/'raw'/f'{split}-{suffix}.gz','rb') as f:
        magic,n=struct.unpack('>II',f.read(8))
        if n!=(60000 if split=='train' else 10000) or magic!=(2051 if kind=='x' else 2049):
            raise ValueError('Unexpected MNIST IDX data')
        if kind=='x' and struct.unpack('>II',f.read(8))!=(28,28):
            raise ValueError('Wrong resolution')
        v=torch.from_numpy(np.frombuffer(f.read(),np.uint8).copy())
        return v.view(n,1,28,28) if kind=='x' else v.view(n)
def load(n=4096):
    if n<1 or n>60000:
        raise ValueError('n must be in 1..60000')
    return (read('train','x')[:n].float()/255,read('train','y')[:n].long(),
            read('t10k','x').float()/255,read('t10k','y').long())
