"""Train a classifier on CIFAR-10 and save its initial and trained weights."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

from data.cifar10 import CIFAR10_DATA
from models.model_registry import model_dict
from reconciliation import reconciliation


def save_checkpoint(model, path):
    """Publish a complete state dict without replacing an earlier checkpoint."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(model.state_dict(), temporary)
        with temporary.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        os.link(temporary, path)
        print(f'{digest}  {path}', flush=True)
    finally:
        temporary.unlink(missing_ok=True)


def train(model_name, dataset, epochs, seed, output, device):
    torch.manual_seed(seed)
    definition = model_dict[model_name]
    model = reconciliation(definition, CIFAR10_DATA, definition.model_builder())
    # Materialize LeNet's lazy linear layer without updating BatchNorm buffers.
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, CIFAR10_DATA.input_channels, *CIFAR10_DATA.input_dimensions))
    model.to(device)
    output.mkdir(parents=True, exist_ok=True)
    prefix = f'{model_name}_cifar10_seed{seed}'
    save_checkpoint(model, output / f'{prefix}_epoch0.pt')
    loader = DataLoader(dataset, batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    model.train()
    for epoch in range(1, epochs + 1):
        for images, labels in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        save_checkpoint(model, output / f'{prefix}_epoch{epoch}.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=('lenet5', 'resnet18'))
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('checkpoints'))
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    dataset = CIFAR10(root='data', train=True, download=True, transform=ToTensor())
    train(args.model, dataset, args.epochs, args.seed, args.output, args.device)


if __name__ == '__main__':
    main()
