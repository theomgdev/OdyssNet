"""Train and export the digit lab on OdyssNet 4.5.1. Run from the web branch root."""
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST

from odyssnet import OdyssNet, OdyssNetTrainer, set_seed


def main():
    set_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = OdyssNet(794, list(range(784)), list(range(784, 794)), device=device)
    trainer = OdyssNetTrainer(model, device=device)

    def load(train):
        ds = MNIST('data', train=train, download=True)
        return ds.data.to(device).float().view(-1, 1, 28, 28) / 255, ds.targets.to(device)

    train, labels = load(True)
    test, truth = load(False)
    targets = F.one_hot(labels, 10).float() * 1.8 - .9

    def inputs(x):
        return (x.flatten(1) - .1307) / .3081

    for epoch in range(15):
        model.train()
        for ids in torch.randperm(len(train), device=device).split(128):
            x = train[ids]
            theta = torch.eye(2, 3, device=device) + torch.empty(len(ids), 2, 3, device=device).uniform_(-.1, .1)
            grid = F.affine_grid(theta, x.shape, align_corners=False)
            x = F.grid_sample(x, grid, align_corners=False)
            loss = trainer.train_batch(inputs(x), targets[ids], thinking_steps=10)
        model.eval()
        with torch.no_grad():
            pred = torch.cat([trainer.predict(inputs(x), thinking_steps=10) for x in test.split(500)])
            print(epoch + 1, loss, (pred.argmax(1) == truth).sum().item(), flush=True)
    tensors = (model.W.T, model.B, model.memory_feedback, model.memory_gate,
               model.norm.weight, model.input_scale, model.output_scale)
    with Path('assets/mnist.bin').open('wb') as out:
        for tensor in tensors:
            tensor.detach().cpu().numpy().astype('<f4').tofile(out)


if __name__ == '__main__':
    main()
