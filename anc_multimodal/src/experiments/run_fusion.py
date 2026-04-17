"""Fusion experiment: Compare fusion strategies across noise scenarios."""
import os
import json

from ..utils.seed import set_seed
from ..simulation.environment import ANCEnvironment
from ..models.fusion import FusedANCModel
from ..models.fxlms import FxLMSController, MultiModalFxLMS
from ..training.trainer import ANCTrainer
from ..training.metrics import noise_reduction_db, frequency_band_nr
from ..utils.plotting import (plot_nr_bar_chart, plot_attention_weights,
                               plot_frequency_band_nr, plot_convergence_curves)


FUSION_CONFIGS = [
    {'name': 'FxLMS (mic)', 'type': 'fxlms', 'mode': 'mic_only'},
    {'name': 'FxLMS (multimodal)', 'type': 'fxlms_mm', 'mode': 'multimodal'},
    {'name': 'DL (mic-only)', 'type': 'dl_miconly', 'mode': 'mic_only'},
    {'name': 'DL (accel-only)', 'type': 'dl_accelonly', 'mode': 'accel_only'},
    {'name': 'DL Concat', 'type': 'fusion_concat', 'fusion': 'concat'},
    {'name': 'DL Learnable', 'type': 'fusion_learnable', 'fusion': 'learnable'},
    {'name': 'DL Attention', 'type': 'fusion_attention', 'fusion': 'attention'},
]


def _resolve_evaluation_settings(config: dict) -> dict:
    """Resolve and sanitize evaluation settings from config."""
    eval_cfg = config.get('evaluation', {})
    primary_metric = eval_cfg.get('primary_metric', 'physical')
    if primary_metric not in ('physical', 'direct'):
        primary_metric = 'physical'

    report_metrics = eval_cfg.get('report_metrics', ['physical', 'direct'])
    if isinstance(report_metrics, str):
        report_metrics = [report_metrics]
    report_metrics = [m for m in report_metrics if m in ('physical', 'direct')]
    if not report_metrics:
        report_metrics = [primary_metric]
    if primary_metric not in report_metrics:
        report_metrics = [primary_metric] + report_metrics

    return {
        'primary_metric': primary_metric,
        'report_metrics': report_metrics,
        'eval_seed': int(eval_cfg.get('eval_seed', 42)),
        'report_test_aggregate': bool(eval_cfg.get('report_test_aggregate', True)),
    }


def _select_metric(metric_map: dict, preferred: str) -> str:
    """Choose metric to use for comparisons/plots."""
    if preferred in metric_map:
        return preferred
    if 'physical' in metric_map:
        return 'physical'
    return next(iter(metric_map))


def run(config: dict):
    """Run fusion comparison experiment."""
    set_seed(config['simulation']['seed'])
    eval_settings = _resolve_evaluation_settings(config)
    primary_metric = eval_settings['primary_metric']
    report_metrics = eval_settings['report_metrics']
    eval_seed = eval_settings['eval_seed']
    if primary_metric != 'physical':
        print("Primary metric overridden to physical for FxLMS comparability.")
        primary_metric = 'physical'

    output_dir = os.path.join(config['experiment']['output_dir'], 'fusion')
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    env = ANCEnvironment(config)
    scenarios_cfg = config['experiment'].get('noise_scenarios', [
        {'type': 'sine', 'frequencies': [100, 200], 'label': 'stationary'},
        {'type': 'non_stationary', 'frequencies': [100, 200, 400], 'label': 'non_stationary'},
        {'type': 'mixed', 'frequencies': [50, 80], 'snr_db': 10, 'label': 'vibration_heavy'},
    ])

    all_results = {}  # {scenario_label: {method_name: metrics}}
    all_attn_weights = {}  # {scenario_label: attn_weights_array}
    all_errors = {}  # {scenario_label: {method_name: error_signal}}
    all_test_aggregate = {}  # {method_name: aggregate metrics}

    print(f"Evaluation primary metric: {primary_metric}")
    print(f"Evaluation metrics reported: {', '.join(report_metrics)}")
    print(f"Evaluation seed: {eval_seed}")

    for fc in FUSION_CONFIGS:
        name = fc['name']
        print(f"\n{'='*60}")
        print(f"Training/Evaluating: {name}")
        print(f"{'='*60}")

        if fc['type'] == 'fxlms':
            # Single-channel FxLMS
            for sc in scenarios_cfg:
                label = sc['label']
                scenario = env.generate_scenario(
                    noise_type=sc['type'], frequencies=sc.get('frequencies'),
                    snr_db=sc.get('snr_db'), seed=eval_seed,
                )
                ctrl = FxLMSController(
                    config['model']['filter_order'],
                    config['model']['fxlms']['mu'],
                    scenario['secondary_path_estimate'],
                )
                result = env.run_online(ctrl, scenario, mode='mic_only')
                fo = config['model']['filter_order']
                d, e = result['disturbance'][fo:], result['error'][fo:]
                metrics = {
                    'physical': {
                        'nr_db': noise_reduction_db(d, e),
                        'band_nr': frequency_band_nr(d, e, env.fs),
                    },
                }
                selected_metric = _select_metric(metrics, primary_metric)
                selected_metrics = metrics[selected_metric]

                all_results.setdefault(label, {})[name] = {
                    'nr_db': selected_metrics['nr_db'],
                    'band_nr': selected_metrics['band_nr'],
                    'selected_metric': selected_metric,
                    'metrics': metrics,
                }
                all_errors.setdefault(label, {})[name] = result['error']
                print(f"  [{label}] physical NR = {selected_metrics['nr_db']:.2f} dB")

        elif fc['type'] == 'fxlms_mm':
            # Multi-modal FxLMS
            for sc in scenarios_cfg:
                label = sc['label']
                scenario = env.generate_scenario(
                    noise_type=sc['type'], frequencies=sc.get('frequencies'),
                    snr_db=sc.get('snr_db'), seed=eval_seed,
                )
                ctrl = MultiModalFxLMS(
                    config['model']['filter_order'],
                    config['model']['fxlms']['mu'],
                    config['model']['fxlms']['mu'] * 0.5,
                    scenario['secondary_path_estimate'],
                )
                result = env.run_online(ctrl, scenario, mode='multimodal')
                fo = config['model']['filter_order']
                d, e = result['disturbance'][fo:], result['error'][fo:]
                metrics = {
                    'physical': {
                        'nr_db': noise_reduction_db(d, e),
                        'band_nr': frequency_band_nr(d, e, env.fs),
                    },
                }
                selected_metric = _select_metric(metrics, primary_metric)
                selected_metrics = metrics[selected_metric]

                all_results.setdefault(label, {})[name] = {
                    'nr_db': selected_metrics['nr_db'],
                    'band_nr': selected_metrics['band_nr'],
                    'selected_metric': selected_metric,
                    'metrics': metrics,
                }
                all_errors.setdefault(label, {})[name] = result['error']
                print(f"  [{label}] physical NR = {selected_metrics['nr_db']:.2f} dB")

        else:
            # DL models -- train then evaluate
            model_config = _build_model_config(config, fc)
            model = FusedANCModel(model_config)
            trainer = ANCTrainer(model, env, model_config)

            train_loader, val_loader, test_scenarios = trainer.generate_training_data(
                num_scenarios=config['training'].get('num_scenarios', 500)
            )
            print("  Training...")
            trainer.train(train_loader, val_loader)

            for sc in scenarios_cfg:
                label = sc['label']
                scenario = env.generate_scenario(
                    noise_type=sc['type'], frequencies=sc.get('frequencies'),
                    snr_db=sc.get('snr_db'), seed=eval_seed,
                )
                result = trainer.evaluate_online(scenario)
                selected_metric = _select_metric(result['metrics'], primary_metric)
                selected_metrics = result['metrics'][selected_metric]
                selected_error = result['error_physical'] if selected_metric == 'physical' else result['error_direct']
                all_results.setdefault(label, {})[name] = {
                    'nr_db': selected_metrics['nr_db'],
                    'band_nr': selected_metrics['band_nr'],
                    'selected_metric': selected_metric,
                    'metrics': result['metrics'],
                }
                all_errors.setdefault(label, {})[name] = selected_error
                metric_str = " | ".join(
                    f"{metric_name} NR = {result['metrics'][metric_name]['nr_db']:.2f} dB"
                    for metric_name in report_metrics
                    if metric_name in result['metrics']
                )
                print(f"  [{label}] {metric_str}")

                # Collect attention weights for attention fusion
                if 'attn_weights' in result and fc['type'] == 'fusion_attention':
                    all_attn_weights[label] = result['attn_weights']

            if eval_settings['report_test_aggregate'] and test_scenarios:
                aggregate = trainer.evaluate_scenarios(test_scenarios)
                all_test_aggregate[name] = aggregate
                print("  Held-out aggregate:")
                for metric_name, stats in aggregate.get('metrics', {}).items():
                    print(f"    {metric_name}: NR mean = {stats['nr_db_mean']:.2f} +/- {stats['nr_db_std']:.2f} dB")

    # ---- Generate plots ----
    # 1. NR bar chart
    nr_chart_data = {}
    for label, methods in all_results.items():
        nr_chart_data[label] = {m: v['nr_db'] for m, v in methods.items()}
    plot_nr_bar_chart(
        nr_chart_data,
        os.path.join(fig_dir, 'fusion_nr_comparison.png'),
        title=f'Noise Reduction ({primary_metric}): All Methods'
    )

    # 2. Attention weights
    if all_attn_weights:
        plot_attention_weights(all_attn_weights, os.path.join(fig_dir, 'attention_weights.png'))

    # 3. Convergence curves per scenario
    for label in all_errors:
        plot_convergence_curves(
            all_errors[label],
            os.path.join(fig_dir, f'convergence_{label}.png'),
            title=f'Convergence - {label}',
        )

    # 4. Frequency band NR for key methods
    for sc in scenarios_cfg:
        label = sc['label']
        band_data = {}
        for method_name in ['FxLMS (mic)', 'DL (mic-only)', 'DL Attention']:
            if method_name in all_results.get(label, {}):
                band_data[method_name] = all_results[label][method_name]['band_nr']
        if band_data:
            plot_frequency_band_nr(band_data, os.path.join(fig_dir, f'band_nr_{label}.png'))

    # 5. Save results
    save_results = {
        'metadata': {
            'primary_metric': primary_metric,
            'report_metrics': report_metrics,
            'eval_seed': eval_seed,
        },
        'scenarios': {},
    }
    for label, methods in all_results.items():
        save_results['scenarios'][label] = {}
        for method_name, metrics in methods.items():
            save_results['scenarios'][label][method_name] = {
                'nr_db': metrics['nr_db'],
                'band_nr': metrics['band_nr'],
                'selected_metric': metrics['selected_metric'],
                'metrics': metrics['metrics'],
            }
    if all_test_aggregate:
        save_results['dl_test_aggregate'] = all_test_aggregate

    with open(os.path.join(output_dir, 'fusion_results.json'), 'w') as f:
        json.dump(save_results, f, indent=2)

    # Print summary table
    print(f"\n{'='*80}")
    print("SUMMARY: Noise Reduction (dB)")
    print(f"{'='*80}")
    header = f"{'Method':<25}"
    for sc in scenarios_cfg:
        header += f" {sc['label']:>15}"
    print(header)
    print("-" * 80)
    for fc in FUSION_CONFIGS:
        name = fc['name']
        row = f"{name:<25}"
        for sc in scenarios_cfg:
            label = sc['label']
            nr = all_results.get(label, {}).get(name, {}).get('nr_db', 0)
            row += f" {nr:>15.2f}"
        print(row)

    print(f"\nFusion experiment complete. Results saved to {output_dir}/")
    return all_results


def _build_model_config(base_config: dict, fusion_cfg: dict) -> dict:
    """Build a model config for a specific fusion experiment."""
    import copy
    config = copy.deepcopy(base_config)
    model_type = fusion_cfg['type']

    if model_type in ('dl_miconly', 'dl_accelonly'):
        config['model']['type'] = model_type
    else:
        config['model']['type'] = model_type
        config['model']['fusion']['method'] = fusion_cfg.get('fusion', 'concat')

    config['experiment']['name'] = fusion_cfg['name'].replace(' ', '_').lower()
    config['experiment']['output_dir'] = os.path.join(
        base_config['experiment']['output_dir'], 'fusion',
        config['experiment']['name']
    )
    os.makedirs(config['experiment']['output_dir'], exist_ok=True)
    return config
