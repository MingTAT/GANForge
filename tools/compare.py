"""Reproduce four small MNIST experiments on the same subset as the replay."""
import argparse
from base64 import b64decode, b64encode
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from dataset import load

ROOT = Path(__file__).resolve().parents[1]
EPOCHS = (0, 1, 5, 10, 30)
SEED = 20261231
BATCH = 64
PROBES = 8
NAMES = ("dcgan", "vae", "conditional", "diffusion")


def rng(offset):
    return torch.Generator().manual_seed(SEED + offset)


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 256),
                                     nn.SiLU(), nn.Linear(256, 32))
        self.decoder = nn.Sequential(nn.Linear(16, 256), nn.SiLU(),
                                     nn.Linear(256, 784), nn.Unflatten(1, (1, 28, 28)))
        self.opt = torch.optim.Adam(self.parameters(), lr=0.002)

    def train_batch(self, x, _):
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        logits = self.decoder(z)
        recon = F.binary_cross_entropy_with_logits(logits, x, reduction="sum")
        kl = 0.5 * (mu.square() + logvar.exp() - logvar - 1).sum()
        loss = (recon + kl) / len(x)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return [loss.detach()]

    def sample(self):
        return self.decoder(torch.randn(PROBES, 16, generator=rng(1))).sigmoid()


class Adversarial(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 32 * 7 * 7, bias=False),
            nn.Unflatten(1, (32, 7, 7)), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Tanh())
        self.judge = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32), nn.LeakyReLU(0.2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 1))

    def setup(self):
        self.go = torch.optim.Adam(self.net.parameters(), lr=0.0005, betas=(0.5, 0.999))
        self.do = torch.optim.Adam(self.judge.parameters(), lr=0.0003, betas=(0.5, 0.999))
        return self

    def synthesize(self, z, labels):
        return self.net(z)

    def cost(self, x, labels, target):
        logits = self.judge(x)
        return F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, target))

    def train_batch(self, x, labels):
        self.judge.requires_grad_(True)
        self.do.zero_grad()
        z = torch.randn(len(x), 64)
        fake = self.synthesize(z, labels)
        d_loss = (self.cost(2 * x - 1, labels, 1.) +
                  self.cost(fake.detach(), labels, 0.)) * 0.5
        d_loss.backward()
        self.do.step()
        self.judge.requires_grad_(False)
        self.go.zero_grad()
        g_loss = self.cost(fake, labels, 1.)
        g_loss.backward()
        self.go.step()
        return [d_loss.detach(), g_loss.detach()]

    def sample(self):
        z = torch.randn(PROBES, 64, generator=rng(1))
        return 0.5 * (self.synthesize(z, torch.arange(PROBES)) + 1)


class Conditional(Adversarial):
    """Class-conditioned generator with an auxiliary classifier discriminator."""
    def __init__(self):
        nn.Module.__init__(self)
        self.net = nn.Sequential(
            nn.Linear(74, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Linear(256, 384), nn.BatchNorm1d(384), nn.LeakyReLU(0.2),
            nn.Linear(384, 784), nn.Tanh(), nn.Unflatten(1, (1, 28, 28)))
        self.judge = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 256), nn.LeakyReLU(0.2), nn.Dropout(0.25),
            nn.Linear(256, 192), nn.LeakyReLU(0.2), nn.Dropout(0.25), nn.Linear(192, 11))

    def synthesize(self, z, labels):
        return self.net(torch.cat((z, 4 * F.one_hot(labels, 10).float()), dim=1))

    def cost(self, x, labels, target):
        logits = self.judge(x)
        authenticity = F.binary_cross_entropy_with_logits(
            logits[:, 0], torch.full_like(logits[:, 0], target))
        return authenticity + F.cross_entropy(logits[:, 1:], labels)


class NoisePredictor(nn.Module):
    """Three resolutions. Preserve pixel detail with encoder-to-decoder skips."""
    def __init__(self):
        super().__init__()
        def conv(ci, co, stride=1):
            return nn.Sequential(nn.Conv2d(ci, co, 3, stride, 1),
                                 nn.GroupNorm(4, co), nn.SiLU())

        self.first = nn.Sequential(conv(3, 8), conv(8, 8))
        self.down = nn.Sequential(conv(8, 16, 2), conv(16, 16))
        self.bottleneck = nn.Sequential(conv(16, 32, 2), conv(32, 32), conv(32, 32))
        self.up = nn.Sequential(conv(48, 16), conv(16, 16))
        self.final = nn.Sequential(conv(24, 8), nn.Conv2d(8, 1, 3, 1, 1))

    def forward(self, x, scale):
        conditioning = torch.cat([scale.sqrt(), (1 - scale).sqrt()], 1)
        a = self.first(torch.cat([x, conditioning.expand(-1, -1, 28, 28)], 1))
        b = self.down(a)
        h = self.bottleneck(b)
        h = self.up(torch.cat([F.interpolate(h, scale_factor=2), b], 1))
        return self.final(torch.cat([F.interpolate(h, scale_factor=2), a], 1))


class Diffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = NoisePredictor().to(memory_format=torch.channels_last)
        self.steps = 48
        time_grid = torch.linspace(0, 1, self.steps + 1, dtype=torch.float64)
        f = torch.cos((time_grid + 0.008) / 1.008 * math.pi / 2).square()
        self.alpha = (f[1:] / f[:-1]).clamp_min(0.001).float()
        self.cum = torch.cumprod(self.alpha, 0)
        self.opt = torch.optim.AdamW(self.parameters(), lr=0.001)

    def train_batch(self, x, _):
        t = torch.randint(self.steps, (len(x),))
        scale = self.cum[t].view(-1, 1, 1, 1)
        noise = torch.randn_like(x)
        noisy = scale.sqrt() * (x * 2 - 1) + (1 - scale).sqrt() * noise
        prediction = self.model(noisy, scale)
        loss = F.mse_loss(prediction, noise)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return [loss.detach()]

    def sample(self, frames=None):
        # DDPM ancestral sampling. Reuse the same noise trajectory for every checkpoint.
        seed = rng(1)
        x = torch.randn(PROBES, 1, 28, 28, generator=seed)
        if frames is not None:
            frames.append((x + 1) / 2)
        for t in reversed(range(self.steps)):
            a, at = self.alpha[t], self.cum[t]
            prev = self.cum[t - 1] if t > 0 else torch.tensor(1.)
            eps = self.model(x, at.expand(PROBES, 1, 1, 1))
            x0 = ((x - (1 - at).sqrt() * eps) / at.sqrt()).clamp(-1, 1)
            x = ((1 - a) * prev.sqrt() * x0 + (1 - prev) * a.sqrt() * x) / (1 - at)
            if t:
                variance = (1 - a) * (1 - prev) / (1 - at)
                x += variance.sqrt() * torch.randn(x.shape, generator=seed)
            if frames is not None:
                frames.append((x + 1) / 2)
        return (x + 1) / 2


def run(name, epochs=EPOCHS, snapshot=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, _, _ = load()
    assert x.shape == (4096, 1, 28, 28) and y.shape == (4096,)
    assert x.min() >= 0 and x.max() <= 1
    torch.manual_seed(SEED)
    shuffle = rng(2)
    model = dict(dcgan=Adversarial, conditional=Conditional,
                 vae=VAE, diffusion=Diffusion)[name]()
    if isinstance(model, Adversarial):
        model.setup()
    print(name, sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    start = time.perf_counter()
    wall, cpu = 0., 0.
    timings = {}
    output = {}
    for epoch in range(max(epochs) + 1):
        losses = []
        if epoch:
            model.train()
            ws, cs = time.perf_counter(), time.process_time()
            for ix in torch.randperm(len(x), generator=shuffle).split(BATCH):
                losses.append(torch.stack(model.train_batch(x[ix], y[ix])))
            assert torch.isfinite(torch.stack(losses)).all()
            wall += time.perf_counter()-ws
            cpu += time.process_time()-cs
        if epoch in epochs:
            timings[epoch] = dict(wall=round(wall,4), cpu=round(cpu,4))
            model.eval()
            with torch.no_grad():
                values = model.sample()
            assert values.shape == (PROBES, 1, 28, 28)
            assert torch.isfinite(values).all()
            payload = (values.clamp(0, 1) * 255).round().byte().contiguous().numpy().tobytes()
            output[epoch] = b64encode(payload).decode("ascii")
            print(name, epoch, round(time.perf_counter() - start, 2), "seconds",
                  torch.stack(losses).mean(0).tolist() if losses else [], flush=True)
    if snapshot is not None:
        torch.save(dict(state=model.state_dict(), timings=timings, samples=output),snapshot)
    return output


def verify(path):
    """Verify vocabulary, tensor counts and checkpoints without modifying samples."""
    script = path.read_text()
    assert script.startswith("window.COMPARE=") and script.endswith(";\n")
    samples = json.loads(script.removeprefix("window.COMPARE=").removesuffix(";\n"))
    assert set(samples) == set(NAMES)
    for name in NAMES:
        row = samples[name]
        assert set(row) == set(map(str, EPOCHS))
        for text in row.values():
            assert len(b64decode(text, validate=True)) == PROBES * 28 * 28
        assert len(set(row.values())) == len(EPOCHS), "Repeated checkpoint: " + name
        if row["0"] != run(name, (0,))[0]:
            raise ValueError("Initial output differs. Check PyTorch version and platform: " + name)
    print("All 160 samples passed length checks. The 32 initial probes match this CPU.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--check", action="store_true", help="Verify existing sample data only")
    parser.add_argument("--record", choices=NAMES, help="Retrain one model and save a data-only checkpoint")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.record:
        if not args.out or args.out.exists(): parser.error("Specify a new --out file")
        run(args.record, snapshot=args.out)
        raise SystemExit(0)
    out = ROOT / "docs" / "comparison.js"
    if args.check:
        verify(out)
        raise SystemExit(0)
    names = ("diffusion", "dcgan", "conditional", "vae")
    if args.workers == 1:
        data = {name: run(name) for name in names}
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
            data = dict(zip(names, pool.map(run, names)))
    data = {name: data[name] for name in NAMES}
    out.write_text("window.COMPARE=" + json.dumps(data, separators=(",", ":")) + ";\n")
