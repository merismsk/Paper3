#!/usr/bin/env python3
"""Quick train + test script.

Supports:
  1) Load a previously trained model (--checkpoint) and skip training
  2) Train for only N epochs (--epochs) for quick sanity check
  3) Specify model type (--model-type): dl_miconly, fusion_attention, etc.

Usage:
  # Eval-only with saved model:
  python3 quick_train_test.py --checkpoint outputs/best_model.pt --model-type dl_miconly

  # Quick 5-epoch train + test:
  python3 quick_train_test.py --epochs 5 --model-type dl_miconly

  # Quick 5-epoch fusion attention:
  python3 quick_train_test.py --epochs 5 --model-type fusion_attention

  # Full 50-epoch train:
  python3 quick_train_test.py --epochs 50 --model-type fusion_attention
"""
import argparse
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.simulation.environment import ANCEnvironment
from src.simulation.paths import apply_path
from src.models.filter_bank import build_model
from src.models.fxlms import FxLMSController, MultiModalFxLMS
from src.training.trainer import ANCTrainer
from src.training.metrics import noise_reduction_db, frequency_band_nr


def get_device():
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def evaluate_model(model, scenario, filter_order, device):
    """Batched eval returning both direct and physical NR."""
    model.eval()
    x, a, d = scenario['reference_mic'], scenario['reference_accel'], scenario['disturbance']
    s = scenario['secondary_path']
    N = len(d)

    x_wins = np.lib.stride_tricks.sliding_window_view(x, filter_order)
    a_wins = np.lib.stride_tricks.sliding_window_view(a, filter_order)

    y_cancel = np.zeros(N)
    with torch.no_grad():
        for start in range(0, x_wins.shape[0], 4096):
            end = min(start + 4096, x_wins.shape[0])
            x_t = torch.from_numpy(np.ascontiguousarray(x_wins[start:end])).float().to(device)
            a_t = torch.from_numpy(np.ascontiguousarray(a_wins[start:end])).float().to(device)
            y_pred, _ = model(x_t, a_t)
            y_cancel[start + filter_order - 1:end + filter_order - 1] = y_pred.cpu().numpy().flatten()

    active_d = d[filter_order:]
    e_direct = (d - y_cancel)[filter_order:]
    e_physical = (d - apply_path(y_cancel, s))[filter_order:]

    return {
        'nr_direct': noise_reduction_db(active_d, e_direct),
        'nr_physical': noise_reduction_db(active_d, e_physical),
        'band_physical': frequency_band_nr(active_d, e_physical, 16000),
    }


def evaluate_fxlms(env, config, scenario, mode='mic_only'):
    """Run FxLMS baseline on a scenario."""
    fo = config['model']['filter_order']
    ctrl_cls = FxLMSController if mode == 'mic_only' else MultiModalFxLMS

    if mode == 'mic_only':
        ctrl = ctrl_cls(fo, config['model']['fxlms']['mu'],
                        scenario['secondary_path_estimate'])
    else:
        ctrl = ctrl_cls(fo, config['model']['fxlms']['mu'],
                        config['model']['fxlms']['mu'] * 0.5,
                        scenario['secondary_path_estimate'])

    result = env.run_online(ctrl, scenario, mode=mode)
    d = result['disturbance'][fo:]
    e = result['error'][fo:]
    return {
        'nr_physical': noise_reduction_db(d, e),
        'band_physical': frequency_band_nr(d, e, env.fs),
    }


def main():
    parser = argparse.ArgumentParser(description='Quick train + test for ANC models')
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--checkpoint', default=None, help='Path to saved model (skip training)')
    parser.add_argument('--epochs', type=int, default=5, help='Training epochs (ignored if --checkpoint)')
    parser.add_argument('--num-scenarios', type=int, default=50, help='Training scenarios (ignored if --checkpoint)')
    parser.add_argument('--model-type', default='dl_miconly',
                        choices=['dl_miconly', 'dl_accelonly', 'fusion_concat',
                                 'fusion_learnable', 'fusion_attention',
                                 'filterbank_attention', 'filterbank_miconly',
                                 'sfanc_baseline'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run-fxlms', action='store_true', help='Also run FxLMS baselines')
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    # Build model config
    model_config = {**config}
    model_config['model'] = {**config['model'], 'type': args.model_type}
    if 'fusion' in args.model_type:
        method = args.model_type.replace('fusion_', '')
        model_config['model']['fusion'] = {**config['model']['fusion'], 'method': method}

    env = ANCEnvironment(config)
    filter_order = config['model']['filter_order']
    scenarios_cfg = config['experiment'].get('noise_scenarios', [
        {'type': 'sine', 'frequencies': [100, 200], 'label': 'stationary'},
        {'type': 'non_stationary', 'frequencies': [100, 200, 400], 'label': 'non_stationary'},
        {'type': 'mixed', 'frequencies': [50, 80], 'snr_db': 10, 'label': 'vibration_heavy'},
    ])

    # ---- FxLMS baselines ----
    if args.run_fxlms:
        print(f"\n{'='*70}")
        print("FxLMS Baselines")
        print(f"{'='*70}")
        for sc in scenarios_cfg:
            scenario = env.generate_scenario(noise_type=sc['type'],
                                              frequencies=sc.get('frequencies'),
                                              snr_db=sc.get('snr_db'), seed=args.seed)
            r = evaluate_fxlms(env, config, scenario, mode='mic_only')
            print(f"  FxLMS (mic)   [{sc['label']}]: Physical NR = {r['nr_physical']:.2f} dB")
            r_mm = evaluate_fxlms(env, config, scenario, mode='multimodal')
            print(f"  FxLMS (multi) [{sc['label']}]: Physical NR = {r_mm['nr_physical']:.2f} dB")

    # ---- DL Model ----
    model = build_model(model_config)
    model.to(device)
    print(f"\nModel: {args.model_type} | Params: {sum(p.numel() for p in model.parameters()):,}")

    if args.checkpoint and os.path.exists(args.checkpoint):
        # Load existing model — skip training
        model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location=device))
        print(f"Loaded checkpoint: {args.checkpoint} (skipping training)")
    else:
        # Train
        if args.checkpoint:
            print(f"WARNING: Checkpoint {args.checkpoint} not found, training from scratch")

        train_config = {**model_config}
        train_config['training'] = {**config['training'],
                                     'epochs': args.epochs,
                                     'num_scenarios': args.num_scenarios,
                                     'patience': max(args.epochs, 5)}
        train_config['experiment'] = {**config['experiment'],
                                       'output_dir': f'outputs/quick_{args.model_type}',
                                       'log_interval': 1}

        trainer = ANCTrainer(model, env, train_config)
        print(f"\nGenerating {args.num_scenarios} training scenarios...")
        t0 = time.time()
        train_loader, val_loader, _ = trainer.generate_training_data(
            num_scenarios=args.num_scenarios)
        print(f"  Data gen: {time.time() - t0:.1f}s")

        print(f"\nTraining for {args.epochs} epochs...")
        t0 = time.time()
        history = trainer.train(train_loader, val_loader)
        print(f"  Training: {time.time() - t0:.1f}s")

    # ---- Evaluate on test scenarios ----
    print(f"\n{'='*70}")
    print(f"{'Scenario':<20} {'Physical NR':>12} {'Direct NR':>12} {'20-200Hz':>10} {'200-1kHz':>10}")
    print(f"{'='*70}")

    for sc in scenarios_cfg:
        scenario = env.generate_scenario(noise_type=sc['type'],
                                          frequencies=sc.get('frequencies'),
                                          snr_db=sc.get('snr_db'), seed=args.seed)
        r = evaluate_model(model, scenario, filter_order, device)
        band = r['band_physical']
        low = band.get('20-200Hz', 0)
        mid = band.get('200-1000Hz', 0)
        print(f"{sc['label']:<20} {r['nr_physical']:>12.2f} {r['nr_direct']:>12.2f} {low:>10.2f} {mid:>10.2f}")

    print(f"{'='*70}")


if __name__ == '__main__':
    main()
