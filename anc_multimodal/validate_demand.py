#!/usr/bin/env python3
"""Quick validation on real DEMAND noise data using trained models."""
import os
import sys
import argparse
import numpy as np
import scipy.io.wavfile as wav
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.simulation.paths import generate_acoustic_path, generate_secondary_path, apply_path, estimate_secondary_path
from src.simulation.sensors import MicrophoneSensor, AccelerometerSensor
from src.models.fusion import FusedANCModel
from src.models.fxlms import FxLMSController, MultiModalFxLMS
from src.training.metrics import noise_reduction_db, frequency_band_nr

DEMAND_DIR = '/Users/manojsingh/Desktop/PhD_Desktop/data_large/DEMAND/data'

# 5 representative environments
ENVIRONMENTS = {
    'DKITCHEN':  {'label': 'Kitchen (domestic)',     'category': 'stationary'},
    'DWASHING':  {'label': 'Washing machine (vib)',  'category': 'vibration'},
    'TCAR':      {'label': 'Car interior (engine)',  'category': 'low_freq'},
    'STRAFFIC':  {'label': 'Street traffic (broad)', 'category': 'non_stationary'},
    'NRIVER':    {'label': 'River (ambient)',         'category': 'broadband'},
}


def load_demand_noise(env_name: str, duration: float = 2.0, offset: float = 10.0,
                      target_fs: int = 16000) -> np.ndarray:
    """Load a clip from a DEMAND environment.

    Args:
        env_name: Environment folder name (e.g. 'DKITCHEN').
        duration: Clip duration in seconds.
        offset: Start offset in seconds (skip the first few seconds).
        target_fs: Target sample rate.
    """
    wav_path = os.path.join(DEMAND_DIR, env_name, 'ch01.wav')
    sr, data = wav.read(wav_path)

    # Convert to float [-1, 1]
    if data.dtype == np.int16:
        data = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float64) / 2147483648.0

    # Extract clip
    start_sample = int(offset * sr)
    end_sample = start_sample + int(duration * sr)
    clip = data[start_sample:end_sample]

    # Resample if needed (DEMAND is already 16kHz, but just in case)
    if sr != target_fs:
        from scipy.signal import resample
        num_samples = int(len(clip) * target_fs / sr)
        clip = resample(clip, num_samples)

    # Normalize to reasonable amplitude
    clip = clip / (np.max(np.abs(clip)) + 1e-8) * 0.5
    return clip


def build_scenario_from_real_noise(noise: np.ndarray, config: dict,
                                    rng: np.random.Generator) -> dict:
    """Build an ANC scenario using real noise through simulated acoustic paths."""
    sim = config['simulation']
    fs = sim['fs']
    sens = sim['sensors']

    # Generate acoustic paths (same as training)
    p_cfg = sim['primary_path']
    s_cfg = sim['secondary_path']
    primary_path = generate_acoustic_path(p_cfg['order'], p_cfg['delay_samples'],
                                           p_cfg['decay_rate'], rng)
    secondary_path = generate_secondary_path(s_cfg['order'], s_cfg['delay_samples'],
                                              s_cfg['decay_rate'], rng)
    s_hat = estimate_secondary_path(secondary_path, 0.0, rng)

    # Pass real noise through simulation
    disturbance = apply_path(noise, primary_path)
    mic = MicrophoneSensor(sens['mic_noise_std'], rng)
    accel = AccelerometerSensor(sens['accel_noise_std'], sens['accel_lowpass_cutoff'],
                                fs, sens['vibration_coupling'], rng)

    reference_mic = mic.observe(noise)
    reference_accel = accel.observe(noise)

    return {
        'noise_source': noise,
        'disturbance': disturbance,
        'reference_mic': reference_mic,
        'reference_accel': reference_accel,
        'primary_path': primary_path,
        'secondary_path': secondary_path,
        'secondary_path_estimate': s_hat,
    }


def evaluate_model_batched(model, scenario, config, device):
    """Batched evaluation (same as quick_train_test.py)."""
    model.eval()
    filter_order = config['model']['filter_order']
    d = scenario['disturbance']
    x = scenario['reference_mic']
    a = scenario['reference_accel']

    x_windows = np.lib.stride_tricks.sliding_window_view(x, filter_order)
    a_windows = np.lib.stride_tricks.sliding_window_view(a, filter_order)
    num_windows = x_windows.shape[0]
    N = len(d)

    y_cancel = np.zeros(N)
    with torch.no_grad():
        for start in range(0, num_windows, 4096):
            end = min(start + 4096, num_windows)
            x_t = torch.from_numpy(np.ascontiguousarray(x_windows[start:end])).float().to(device)
            a_t = torch.from_numpy(np.ascontiguousarray(a_windows[start:end])).float().to(device)
            y_pred, _ = model(x_t, a_t)
            pred_start = start + filter_order - 1
            pred_end = end + filter_order - 1
            y_cancel[pred_start:pred_end] = y_pred.cpu().numpy().flatten()

    # Physical evaluation
    error_physical = d - apply_path(y_cancel, scenario['secondary_path'])
    fo = filter_order
    active_d = d[fo:]
    active_e = error_physical[fo:]
    nr = noise_reduction_db(active_d, active_e)
    band = frequency_band_nr(active_d, active_e, config['simulation']['fs'])
    return nr, band


def evaluate_fxlms(scenario, config):
    """Run FxLMS on a scenario."""
    filter_order = config['model']['filter_order']
    mu = config['model']['fxlms']['mu']
    s_hat = scenario['secondary_path_estimate']
    d = scenario['disturbance']
    x = scenario['reference_mic']
    s = scenario['secondary_path']
    N = len(d)

    ctrl = FxLMSController(filter_order, mu, s_hat)
    y_cancel = np.zeros(N)
    error = np.zeros(N)
    s_len = len(s)

    for n in range(filter_order, N):
        x_buf = x[n:n - filter_order:-1]
        y_cancel[n] = ctrl.predict(x_buf)
        conv_sum = sum(s[k] * y_cancel[n - k] for k in range(min(s_len, n + 1)))
        error[n] = d[n] - conv_sum
        ctrl.update(error[n], x_buf)

    fo = filter_order
    nr = noise_reduction_db(d[fo:], error[fo:])
    band = frequency_band_nr(d[fo:], error[fo:], config['simulation']['fs'])
    return nr, band


def main():
    parser = argparse.ArgumentParser(description='Validate on DEMAND real noise')
    parser.add_argument('--checkpoint', type=str, default='outputs/best_model.pt')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--duration', type=float, default=2.0)
    parser.add_argument('--model-type', type=str, default='fusion_attention')
    parser.add_argument('--run-fxlms', action='store_true')
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config['simulation']['seed'])

    # Device
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")

    # Load model
    config['model']['type'] = args.model_type
    model = FusedANCModel(config)
    if os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print(f"WARNING: No checkpoint at {args.checkpoint}, using random weights!")
    model.to(device)

    rng = np.random.default_rng(config['simulation']['seed'])

    print(f"\n{'='*80}")
    print(f"DEMAND Real Noise Validation ({args.duration}s clips)")
    print(f"{'='*80}")

    if args.run_fxlms:
        print(f"\n{'Environment':<30} {'Category':<15} {'FxLMS NR':>10} {'DL NR':>10} {'DL 20-200Hz':>12} {'DL 200-1kHz':>12}")
        print("-" * 90)
    else:
        print(f"\n{'Environment':<30} {'Category':<15} {'DL NR':>10} {'20-200Hz':>12} {'200-1kHz':>12}")
        print("-" * 80)

    for env_name, info in ENVIRONMENTS.items():
        noise = load_demand_noise(env_name, duration=args.duration)
        scenario = build_scenario_from_real_noise(noise, config, rng)

        # DL evaluation
        dl_nr, dl_band = evaluate_model_batched(model, scenario, config, device)

        if args.run_fxlms:
            fxlms_nr, _ = evaluate_fxlms(scenario, config)
            print(f"{info['label']:<30} {info['category']:<15} {fxlms_nr:>10.2f} {dl_nr:>10.2f} "
                  f"{dl_band.get('20-200Hz', 0):>12.2f} {dl_band.get('200-1000Hz', 0):>12.2f}")
        else:
            print(f"{info['label']:<30} {info['category']:<15} {dl_nr:>10.2f} "
                  f"{dl_band.get('20-200Hz', 0):>12.2f} {dl_band.get('200-1000Hz', 0):>12.2f}")

    print(f"\n{'='*80}")
    print("Validation uses real DEMAND noise -> simulated acoustic paths -> trained model")
    print("This tests generalization from synthetic to real noise characteristics.")


if __name__ == '__main__':
    main()
