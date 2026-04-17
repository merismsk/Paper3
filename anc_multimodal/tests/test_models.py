"""Tests for the model layer."""
import os
import sys
import numpy as np
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.fxlms import FxLMSController, MultiModalFxLMS
from src.models.controller import MLPController, CNN1DController
from src.models.fusion import (ConcatFusion, LearnableFusion, AttentionFusion,
                                FusedANCModel)
from src.utils.config import load_config


@pytest.fixture
def config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'default.yaml')
    return load_config(config_path)


class TestFxLMS:
    def test_predict(self):
        s_hat = np.array([0.5, 0.3, 0.1])
        ctrl = FxLMSController(32, 0.001, s_hat)
        x = np.random.randn(32)
        y = ctrl.predict(x)
        assert isinstance(y, float)

    def test_update(self):
        s_hat = np.array([0.5, 0.3, 0.1])
        ctrl = FxLMSController(32, 0.001, s_hat)
        x = np.random.randn(32)
        w_before = ctrl.w.copy()
        ctrl.update(1.0, x)
        # Weights should have changed
        assert not np.allclose(ctrl.w, w_before)

    def test_multimodal_fxlms(self):
        s_hat = np.array([0.5, 0.3])
        mm = MultiModalFxLMS(32, 0.001, 0.0005, s_hat)
        x = np.random.randn(32)
        a = np.random.randn(32)
        y = mm.predict(x, a)
        assert isinstance(y, float)


class TestControllers:
    def test_mlp_shape(self):
        model = MLPController(64, [128, 64])
        x = torch.randn(8, 64)
        y = model(x)
        assert y.shape == (8, 1)

    def test_cnn_shape(self):
        model = CNN1DController(1, 64, [32, 64])
        x = torch.randn(8, 1, 64)
        y = model(x)
        assert y.shape == (8, 1)

    def test_cnn_multichannel(self):
        model = CNN1DController(2, 64, [32, 64])
        x = torch.randn(8, 2, 64)
        y = model(x)
        assert y.shape == (8, 1)

    def test_model_params_reasonable(self):
        model = MLPController(64, [128, 64])
        params = sum(p.numel() for p in model.parameters())
        assert params < 100000  # Keep lightweight


class TestFusion:
    def test_concat_fusion(self):
        fusion = ConcatFusion(64, 64)
        a = torch.randn(8, 64)
        v = torch.randn(8, 64)
        out, attn = fusion(a, v)
        assert out.shape == (8, 128)
        assert attn is None

    def test_learnable_fusion(self):
        fusion = LearnableFusion(64, 64, 32)
        a = torch.randn(8, 64)
        v = torch.randn(8, 64)
        out, gate = fusion(a, v)
        assert out.shape == (8, 32)

    def test_attention_fusion(self):
        fusion = AttentionFusion(64, 64, 4)
        a = torch.randn(8, 64)
        v = torch.randn(8, 64)
        out, attn_w = fusion(a, v)
        assert out.shape == (8, 64)
        assert attn_w is not None
        assert attn_w.shape[2] == 2  # 2 tokens
        assert attn_w.shape[3] == 2

    def test_fused_model_miconly(self, config):
        cfg = config.copy()
        cfg['model'] = {**config['model'], 'type': 'dl_miconly'}
        model = FusedANCModel(cfg)
        x = torch.randn(4, 64)
        y, attn = model(x)
        assert y.shape == (4, 1)
        assert attn is None

    def test_fused_model_attention(self, config):
        model = FusedANCModel(config)
        x = torch.randn(4, 64)
        a = torch.randn(4, 64)
        y, attn = model(x, a)
        assert y.shape == (4, 1)
        assert attn is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
