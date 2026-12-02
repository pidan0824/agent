"""Loading failures must not silently return a usable-looking ranker."""
from pathlib import Path
import tempfile
import unittest
import torch
from agent_simulation.platform.ranking.checkpoints import CheckpointLoading, load_checkpoint


class Ranker(CheckpointLoading, torch.nn.Linear):
    pass


class CheckpointTests(unittest.TestCase):
    def test_missing_and_incomplete_weights_raise_without_mutating_model(self):
        model = Ranker(2, 1)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pt'
            with self.assertRaises(FileNotFoundError) as raised:
                model.load_model(path)
            self.assertIn(str(path), raised.exception.__notes__[0])
            torch.save({'weight': torch.zeros_like(before['weight'])}, path)
            with self.assertRaisesRegex(ValueError, 'missing'):
                model.load_model(path)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, before[k]))
            torch.save({'model_state_dict': before}, path)
            load_checkpoint(model, path)
