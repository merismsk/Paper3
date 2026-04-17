#!/usr/bin/env python3
"""Quick eval-only script: load a saved model and evaluate on test scenarios.

Usage:
  python3 eval_only.py --config configs/default.yaml --checkpoint outputs/best_model.pt
  python3 eval_only.py --config configs/default.yaml --checkpoint outputs/best_model.pt --metric direct
"""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.simulation.environment import ANCEnvironment
from src.simulation.paths import apply_path
from src.models.filter_bank import build_model
from src.training.metrics import noise_reduction_db, frequency_band_nr


def evaluate_model(model, scenario, filter_order, device, secondary_path):
    """Run batched evaluation and return both direct and physical NR."""
    model.eval()
    x = scenario['reference_mic']
    a = scenario['reference_accel']
    d = scenario['disturbance']
    N = len(d)

    x_windows = np.lib.stride_tricks.sliding_window_view(x, filter_order)
    a_windows = np.lib.stride_tricks.sliding_window_view(a, filter_order)
    num_windows = x_windows.shape[0]

    y_cancel = np.zeros(N)
    batch_size = 4096

    with torch.no_grad():
        for start in range(0, num_windows, batch_size):
            end = min(start + batch_size, num_windows)
            x_t = torch.from_numpy(np.ascontiguousarray(x_windows[start:end])).float().to(device)
            a_t = torch.from_numpy(np.ascontiguousarray(a_windows[start:end])).float().to(device)
            y_pred, _ = model(x_t, a_t)
            pred_start = start + filter_order - 1
            pred_end = end + filter_order - 1
            y_cancel[pred_start:pred_end] = y_pred.cpu().numpy().flatten()

    # Both metrics
    error_direct = d - y_cancel
    error_physical = d - apply_path(y_cancel, secondary_path)

    active_d = d[filter_order:]
    nr_direct = noise_reduction_db(active_d, error_direct[filter_order:])
    nr_physical = noise_reduction_db(active_d, error_physical[filter_order:])
    band_direct = frequency_band_nr(active_d, error_direct[filter_order:], 16000)
    band_physical = frequency_band_nr(active_d, error_physical[filter_order:], 16000)

    return {
        'nr_direct': nr_direct,
        'nr_physical': nr_physical,
        'band_direct': band_direct,
        'band_physical': band_physical,
    }


def main():
    parser = argparse.ArgumentParser(description='Eval-only for saved ANC model')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--checkpoint', type=str, default='outputs/best_model.pt')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(args.seed)

    # Device
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")

    # Load model
    config_miconly = {**config, 'model': {**config['model'], 'type': 'dl_miconly'}}
    model = build_model(config_miconly)
    if os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location=device))
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print(f"WARNING: No checkpoint found at {args.checkpoint}, using random weights")
    model.to(device)

    env = ANCEnvironment(config)
    filter_order = config['model']['filter_order']

    scenarios_cfg = config['experiment'].get('noise_scenarios', [
        {'type': 'sine', 'frequencies': [100, 200], 'label': 'stationary'},
        {'type': 'non_stationary', 'frequencies': [100, 200, 400], 'label': 'non_stationary'},
        {'type': 'mixed', 'frequencies': [50, 80], 'snr_db': 10, 'label': 'vibration_heavy'},
    ])

    print(f"\n{'='*70}")
    print(f"{'Scenario':<20} {'Direct NR (dB)':>15} {'Physical NR (dB)':>18}")
    print(f"{'='*70}")

    for sc in scenarios_cfg:
        scenario = env.generate_scenario(
            noise_type=sc['type'], frequencies=sc.get('frequencies'),
            snr_db=sc.get('snr_db'), seed=args.seed,
        )
        result = evaluate_model(model, scenario, filter_order, device,
                                scenario['secondary_path'])
        print(f"{sc['label']:<20} {result['nr_direct']:>15.2f} {result['nr_physical']:>18.2f}")

        # Per-band breakdown
        for band, nr_val in result['band_direct'].items():
            phys_val = result['band_physical'].get(band, 0)
            print(f"  {band:<18} {nr_val:>15.2f} {phys_val:>18.2f}")

    print(f"{'='*70}")
    print("\nDirect = e = d - y (model output directly cancels disturbance)")
    print("Physical = e = d - S(z)*y (model output goes through secondary path)")
    print("\nIf Direct >> Physical, the model needs S(z)-aware training.")


if __name__ == '__main__':
    main()
