import hashlib

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from torch.utils.data import TensorDataset

from train_model import CIFAR10_DATA, model_dict, reconciliation, train


class CheckpointTest(unittest.TestCase):
    def test_lenet(self):
        self.check_epochs('lenet5')

    def test_resnet(self):
        self.check_epochs('resnet18')

    def check_epochs(self, name):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp_path = Path(directory.name)
        images = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(3))
        dataset = TensorDataset(images, torch.tensor([1, 2]))
        output = StringIO()
        with redirect_stdout(output):
            train(name, dataset, 1, 42, tmp_path, 'cpu')
        printed = output.getvalue()
        definition = model_dict[name]
        predictions = []
        first_weights = []
        for epoch in (0, 1):
            path = tmp_path / f'{name}_cifar10_seed42_epoch{epoch}.pt'
            with path.open('rb') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() in printed
            model = reconciliation(definition, CIFAR10_DATA, definition.model_builder())
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
            first_weights.append(next(model.parameters()).detach().clone())
            model.eval()
            with torch.no_grad():
                predictions.append(model(images))
        assert torch.isfinite(torch.stack(predictions)).all()
        assert not torch.equal(*predictions)
        assert not torch.equal(*first_weights)
