"""Tests for the simulation layer."""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.simulation.noise import (generate_sine_noise, generate_white_noise,
                                   generate_mixed_noise, generate_nonstationary_noise,
                                   generate_noise)
from src.simulation.paths import (generate_acoustic_path, apply_path,
                                   generate_secondary_path, estimate_secondary_path)
from src.simulation.sensors import MicrophoneSensor, AccelerometerSensor
from src.simulation.environment import ANCEnvironment
from src.utils.config import load_config


@pytest.fixture
def config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'default.yaml')
    return load_config(config_path)


class TestNoise:
    def test_sine_noise_shape(self):
        signal = generate_sine_noise(16000, 1.0, [100, 200])
        assert signal.shape == (16000,)

    def test_sine_noise_frequency_content(self):
        fs = 16000
        signal = generate_sine_noise(fs, 1.0, [100], amplitudes=[1.0],
                                      rng=np.random.default_rng(42))
        fft = np.abs(np.fft.rfft(signal))
        freqs = np.fft.rfftfreq(len(signal), 1/fs)
        peak_freq = freqs[np.argmax(fft)]
        assert abs(peak_freq - 100) < 2  # Within 2 Hz

    def test_white_noise_mean_zero(self):
        signal = generate_white_noise(16000, 1.0, rng=np.random.default_rng(42))
        assert abs(np.mean(signal)) < 0.1

    def test_mixed_noise_shape(self):
        signal = generate_mixed_noise(16000, 1.0, [100, 200], 20.0,
                                       rng=np.random.default_rng(42))
        assert signal.shape == (16000,)

    def test_nonstationary_noise_shape(self):
        signal = generate_nonstationary_noise(16000, 1.0, [100, 200],
                                               rng=np.random.default_rng(42))
        assert signal.shape == (16000,)

    def test_generate_noise_factory(self):
        for noise_type in ['sine', 'white', 'mixed', 'non_stationary']:
            signal = generate_noise(noise_type, 16000, 1.0, [100],
                                     rng=np.random.default_rng(42))
            assert len(signal) == 16000


class TestPaths:
    def test_acoustic_path_shape(self):
        h = generate_acoustic_path(64, 10)
        assert h.shape == (64,)

    def test_acoustic_path_delay(self):
        h = generate_acoustic_path(64, 10, rng=np.random.default_rng(42))
        # Before delay should be zero
        assert np.allclose(h[:10], 0.0)

    def test_apply_path_length(self):
        signal = np.random.randn(1000)
        h = generate_acoustic_path(32, 5)
        output = apply_path(signal, h)
        assert len(output) == len(signal)

    def test_secondary_path_differs(self):
        rng = np.random.default_rng(42)
        p = generate_acoustic_path(64, 10, rng=rng)
        rng2 = np.random.default_rng(43)
        s = generate_secondary_path(32, 5, rng=rng2)
        assert p.shape != s.shape or not np.allclose(p[:32], s)

    def test_path_estimate_perfect(self):
        s = generate_secondary_path(32, 5, rng=np.random.default_rng(42))
        s_hat = estimate_secondary_path(s, mismatch_level=0.0)
        assert np.allclose(s, s_hat)


class TestSensors:
    def test_microphone_adds_noise(self):
        mic = MicrophoneSensor(0.01, rng=np.random.default_rng(42))
        signal = np.ones(1000)
        observed = mic.observe(signal)
        assert not np.allclose(signal, observed)
        assert np.std(observed - signal) < 0.1

    def test_accelerometer_lowpass(self):
        rng = np.random.default_rng(42)
        accel = AccelerometerSensor(0.01, 500, 16000, 0.3, rng)
        # High-frequency signal should be attenuated
        t = np.arange(16000) / 16000
        hf_signal = np.sin(2 * np.pi * 4000 * t)
        observed = accel.observe(hf_signal)
        # Observed power should be less than input (lowpass attenuates HF)
        assert np.mean(observed ** 2) < np.mean(hf_signal ** 2)


class TestEnvironment:
    def test_generate_scenario(self, config):
        env = ANCEnvironment(config)
        scenario = env.generate_scenario(seed=42)
        assert 'noise_source' in scenario
        assert 'disturbance' in scenario
        assert 'reference_mic' in scenario
        assert 'reference_accel' in scenario
        assert len(scenario['disturbance']) == int(config['simulation']['fs'] * config['simulation']['duration'])

    def test_zero_cancel_gives_disturbance(self, config):
        env = ANCEnvironment(config)
        scenario = env.generate_scenario(seed=42)
        d = scenario['disturbance']
        y_zero = np.zeros_like(d)
        error = env.compute_error(d, y_zero)
        assert np.allclose(error, d)

    def test_compute_error_with_cancel(self, config):
        env = ANCEnvironment(config)
        scenario = env.generate_scenario(seed=42)
        d = scenario['disturbance']
        # Verify that applying some cancellation changes the error
        y_nonzero = np.ones_like(d) * 0.01
        error = env.compute_error(d, y_nonzero)
        # Error should differ from disturbance when y is nonzero
        assert not np.allclose(error, d)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
