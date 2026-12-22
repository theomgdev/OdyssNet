"""Sparse core probe: MNIST accuracy per parameter on the CPU, one arm a run.

Pixels are neurons, as in `examples/convergence_mnist.py`: 784 inputs, 10
outputs, and `--hidden` more neurons after them. Two questions:

    density  fixed neurons, fewer synapses:  --density 0.25
    width    the same live synapses on more neurons:
             --hidden 794 --density 0.25  against  --hidden 0

    python research/runs/2026-12-23-sparse-core.py --seed 42

`--size 14` resizes to 14x14 (196 inputs) as `convergence_mnist_scaled.py`
does. `--unscaled` undoes the 1/sqrt(density) init scale, as the control for
it. A run prints one line: its arm, live parameters, accuracy, seconds; the
lines of the Dec 23 run are in the `.jsonl` beside this file.
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from torchvision import datasets

from odyssnet import OdyssNet, OdyssNetTrainer, set_seed


def load(root, train, n, size):
    ds = datasets.MNIST(root=root, train=train, download=False)
    x = ds.data[:n].float().div(255).unsqueeze(1)
    if size != 28:
        x = F.interpolate(x, size=(size, size), mode='bilinear', antialias=True)
    return x.sub(0.1307).div(0.3081).flatten(1), ds.targets[:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=os.path.join(os.path.dirname(__file__), '..', '..', 'data'))
    p.add_argument('--size', type=int, default=28)
    p.add_argument('--hidden', type=int, default=0)
    p.add_argument('--density', type=float, default=None)
    p.add_argument('--unscaled', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train', type=int, default=3000)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--steps', type=int, default=10)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    set_seed(a.seed)

    xtr, ytr = load(a.data, True, a.train, a.size)
    xte, yte = load(a.data, False, 10000, a.size)
    pixels = xtr.shape[1]
    model = OdyssNet(num_neurons=pixels + 10 + a.hidden, input_ids=list(range(pixels)),
                     output_ids=list(range(pixels, pixels + 10)), pulse_mode=True,
                     device='cpu', density=a.density)
    if a.unscaled and model.W_mask is not None:
        with torch.no_grad():
            model.W.mul_(model.density ** 0.5)
    trainer = OdyssNetTrainer(model, device='cpu')

    order = torch.Generator().manual_seed(a.seed)
    start = time.time()
    for _ in range(a.epochs):
        loss, perm = 0.0, torch.randperm(len(xtr), generator=order)
        for i in range(0, len(xtr), a.batch):
            idx = perm[i:i + a.batch]
            target = torch.full((len(idx), 10), -0.9).scatter_(1, ytr[idx, None], 0.9)
            loss += trainer.train_batch(xtr[idx], target, thinking_steps=a.steps) * len(idx)
    seconds = time.time() - start

    correct = sum(int((trainer.predict(xte[i:i + 1000], thinking_steps=a.steps).argmax(1)
                       == yte[i:i + 1000]).sum()) for i in range(0, len(xte), 1000))
    print(json.dumps(dict(
        size=a.size, neurons=model.num_neurons, density=a.density, unscaled=a.unscaled,
        seed=a.seed, train=a.train, epochs=a.epochs, params=model.get_num_params(),
        synapses=int(model.W_mask.sum()) if model.W_mask is not None
        else model.num_neurons * (model.num_neurons - 1),
        train_loss=round(loss / len(xtr), 4), acc=round(100 * correct / len(xte), 2),
        seconds=round(seconds, 1))), flush=True)


if __name__ == '__main__':
    main()
