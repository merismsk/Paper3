#!/usr/bin/env python3
"""Entry point for Multi-Modal ANC experiments."""
import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.config import load_config_with_defaults
from src.utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description='Multi-Modal ANC Simulation Framework')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to experiment config YAML')
    parser.add_argument('--defaults', type=str, default='configs/default.yaml',
                        help='Path to defaults config (for override merging)')
    parser.add_argument('--experiment', type=str, required=True,
                        choices=['baseline', 'fusion', 'ablation'],
                        help='Which experiment to run')
    parser.add_argument('--seed', type=int, default=None,
                        help='Override random seed')
    args = parser.parse_args()

    # Load config
    if args.config == args.defaults:
        config = load_config_with_defaults(args.config)
    else:
        config = load_config_with_defaults(args.config, args.defaults)

    if args.seed is not None:
        config['simulation']['seed'] = args.seed

    set_seed(config['simulation']['seed'])

    print(f"Running experiment: {args.experiment}")
    print(f"Config: {args.config}")
    print(f"Seed: {config['simulation']['seed']}")
    print()

    if args.experiment == 'baseline':
        from src.experiments.run_baseline import run
    elif args.experiment == 'fusion':
        from src.experiments.run_fusion import run
    elif args.experiment == 'ablation':
        from src.experiments.run_ablation import run

    run(config)


if __name__ == '__main__':
    main()
