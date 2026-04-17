"""Tests for training infrastructure."""
import os
import sys
import numpy as np
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.training.loss import mse_loss, SecondaryPathLoss
from src.training.metrics import noise_reduction_db, convergence_time, frequency_band_nr
from src.simulation.environment import ANCEnvironment
from src.models.fusion import FusedANCModel
from src.training.trainer import ANCTrainer
from src.utils.config import load_config
from src.utils.seed import set_seed


@pytest.fixture
def config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'default.yaml')
    cfg = load_config(config_path)
    # Use smaller values for testing
    cfg['training']['epochs'] = 2
    cfg['training']['num_scenarios'] = 10
    cfg['training']['batch_size'] = 16
    cfg['training']['patience'] = 5
    cfg['experiment']['output_dir'] = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'test')
    return cfg


class TestLoss:
    def test_mse_loss(self):
        error = torch.randn(10)
        loss = mse_loss(error)
        assert loss.item() > 0

    def test_secondary_path_loss_single(self):
        s = torch.tensor([0.5, 0.3, 0.1])
        criterion = SecondaryPathLoss(s)
        y = torch.randn(4, 1)
        d = torch.randn(4, 1)
        loss = criterion(y, d)
        assert loss.item() > 0


class TestMetrics:
    def test_noise_reduction_positive(self):
        d = np.random.randn(1000)
        e = d * 0.1  # 90% reduction
        nr = noise_reduction_db(d, e)
        assert nr > 0

    def test_noise_reduction_zero(self):
        d = np.random.randn(1000)
        nr = noise_reduction_db(d, d)
        assert abs(nr) < 0.1

    def test_convergence_time(self):
        # Create signal that starts high and decays
        error = np.concatenate([np.random.randn(1000), 0.01 * np.random.randn(1000)])
        ct = convergence_time(error, threshold_db=10.0, fs=16000, window_size=256)
        assert ct > 0 or ct == -1.0

    def test_frequency_band_nr(self):
        rng = np.random.default_rng(42)
        d = rng.standard_normal(16000)
        e = d * 0.5
        result = frequency_band_nr(d, e, 16000)
        assert '20-200Hz' in result
        assert '200-1000Hz' in result


class TestTrainer:
    def test_training_pipeline(self, config):
        set_seed(42)
        os.makedirs(config['experiment']['output_dir'], exist_ok=True)

        env = ANCEnvironment(config)
        model = FusedANCModel(config)
        trainer = ANCTrainer(model, env, config)

        train_loader, val_loader, test_scenarios = trainer.generate_training_data(
            num_scenarios=10
        )
        assert train_loader is not None

        history = trainer.train(train_loader, val_loader)
        assert 'train_loss' in history
        assert len(history['train_loss']) > 0
        # Loss should decrease (or at least not explode)
        assert history['train_loss'][-1] < history['train_loss'][0] * 10


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
