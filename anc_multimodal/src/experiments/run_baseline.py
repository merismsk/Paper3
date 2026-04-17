"""Baseline experiment: FxLMS vs DL mic-only across noise scenarios."""
import os
import json

from ..utils.seed import set_seed
from ..simulation.environment import ANCEnvironment
from ..models.fxlms import FxLMSController
from ..models.fusion import FusedANCModel
from ..training.trainer import ANCTrainer
from ..training.metrics import noise_reduction_db, convergence_time, frequency_band_nr
from ..utils.plotting import (plot_convergence_curves, plot_nr_bar_chart,
                               plot_frequency_band_nr)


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
    """Run baseline comparison experiment."""
    set_seed(config['simulation']['seed'])
    eval_settings = _resolve_evaluation_settings(config)
    primary_metric = eval_settings['primary_metric']
    report_metrics = eval_settings['report_metrics']
    eval_seed = eval_settings['eval_seed']
    if primary_metric != 'physical':
        print("Primary metric overridden to physical for FxLMS comparability.")
        primary_metric = 'physical'

    output_dir = os.path.join(config['experiment']['output_dir'], 'baseline')
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    env = ANCEnvironment(config)
    scenarios_cfg = config['experiment'].get('noise_scenarios', [
        {'type': 'sine', 'frequencies': [100, 200], 'label': 'stationary'},
        {'type': 'non_stationary', 'frequencies': [100, 200, 400], 'label': 'non_stationary'},
        {'type': 'mixed', 'frequencies': [50, 80], 'snr_db': 10, 'label': 'vibration_heavy'},
    ])
    scenario_labels = [sc['label'] for sc in scenarios_cfg]

    print(f"Evaluation primary metric: {primary_metric}")
    print(f"Evaluation metrics reported: {', '.join(report_metrics)}")
    print(f"Evaluation seed: {eval_seed}")

    # ---- FxLMS baseline ----
    fxlms_results = {}
    for sc in scenarios_cfg:
        label = sc['label']
        scenario = env.generate_scenario(
            noise_type=sc['type'],
            frequencies=sc.get('frequencies'),
            snr_db=sc.get('snr_db'),
            seed=eval_seed,
        )
        controller = FxLMSController(
            filter_order=config['model']['filter_order'],
            mu=config['model']['fxlms']['mu'],
            secondary_path_estimate=scenario['secondary_path_estimate'],
        )
        result = env.run_online(controller, scenario, mode='mic_only')
        d = result['disturbance'][config['model']['filter_order']:]
        e = result['error'][config['model']['filter_order']:]
        fxlms_nr = noise_reduction_db(d, e)
        fxlms_conv = convergence_time(result['error'], 3.0, env.fs)
        fxlms_band = frequency_band_nr(d, e, env.fs)
        fxlms_results[label] = {
            'nr_db': fxlms_nr,
            'convergence_time': fxlms_conv,
            'band_nr': fxlms_band,
            'selected_metric': 'physical',
            'metrics': {
                'physical': {
                    'nr_db': fxlms_nr,
                    'convergence_time': fxlms_conv,
                    'band_nr': fxlms_band,
                },
            },
            'error': result['error'],
        }
        print(f"FxLMS [{label}]: physical NR = {fxlms_results[label]['nr_db']:.2f} dB")

    # ---- DL mic-only ----
    dl_config = config.copy()
    dl_config['model'] = {**config['model'], 'type': 'dl_miconly'}
    dl_model = FusedANCModel(dl_config)
    trainer = ANCTrainer(dl_model, env, dl_config)

    print("\nGenerating training data...")
    train_loader, val_loader, test_scenarios = trainer.generate_training_data(
        num_scenarios=config['training'].get('num_scenarios', 500)
    )
    print("Training DL mic-only model...")
    history = trainer.train(train_loader, val_loader)

    dl_results = {}
    for sc in scenarios_cfg:
        label = sc['label']
        scenario = env.generate_scenario(
            noise_type=sc['type'],
            frequencies=sc.get('frequencies'),
            snr_db=sc.get('snr_db'),
            seed=eval_seed,
        )
        result = trainer.evaluate_online(scenario)
        selected_metric = _select_metric(result['metrics'], primary_metric)
        selected_metrics = result['metrics'][selected_metric]
        selected_error = result['error_physical'] if selected_metric == 'physical' else result['error_direct']
        dl_results[label] = {
            'selected_metric': selected_metric,
            'metrics': result['metrics'],
            # Backward-compatible aliases (point to selected metric).
            'nr_db': selected_metrics['nr_db'],
            'convergence_time': selected_metrics['convergence_time'],
            'band_nr': selected_metrics['band_nr'],
            'error': selected_error,
            'error_physical': result['error_physical'],
            'error_direct': result['error_direct'],
        }
        metric_str = " | ".join(
            f"{metric_name} NR = {result['metrics'][metric_name]['nr_db']:.2f} dB"
            for metric_name in report_metrics
            if metric_name in result['metrics']
        )
        print(f"DL mic-only [{label}]: {metric_str}")

    dl_test_aggregate = None
    if eval_settings['report_test_aggregate'] and test_scenarios:
        dl_test_aggregate = trainer.evaluate_scenarios(test_scenarios)
        print("\nDL mic-only held-out test aggregate:")
        for metric_name, stats in dl_test_aggregate.get('metrics', {}).items():
            print(f"  {metric_name}: NR mean = {stats['nr_db_mean']:.2f} +/- {stats['nr_db_std']:.2f} dB")

    # ---- Generate plots ----
    # NR comparison bar chart
    nr_comparison = {}
    for label in scenario_labels:
        nr_comparison[label] = {
            'FxLMS': fxlms_results[label]['nr_db'],
            'DL (mic-only)': dl_results[label]['nr_db'],
        }
    plot_nr_bar_chart(
        nr_comparison,
        os.path.join(fig_dir, 'baseline_nr_comparison.png'),
        title=f'Noise Reduction ({primary_metric})',
    )

    # Convergence curves per scenario
    for sc in scenarios_cfg:
        label = sc['label']
        plot_convergence_curves(
            {'FxLMS': fxlms_results[label]['error'],
             'DL (mic-only)': dl_results[label]['error']},
            os.path.join(fig_dir, f'convergence_{label}.png'),
            title=f'Convergence - {label}',
        )

    # Frequency band NR
    for sc in scenarios_cfg:
        label = sc['label']
        band_data = {
            'FxLMS': fxlms_results[label]['band_nr'],
            'DL (mic-only)': dl_results[label]['band_nr'],
        }
        plot_frequency_band_nr(band_data, os.path.join(fig_dir, f'band_nr_{label}.png'))

    # Save numerical results
    save_results = {
        'metadata': {
            'primary_metric': primary_metric,
            'report_metrics': report_metrics,
            'eval_seed': eval_seed,
        },
        'scenarios': {},
    }
    for label in scenario_labels:
        save_results['scenarios'][label] = {
            'FxLMS': {'nr_db': fxlms_results[label]['nr_db'],
                      'convergence_time': fxlms_results[label]['convergence_time'],
                      'band_nr': fxlms_results[label]['band_nr'],
                      'selected_metric': fxlms_results[label]['selected_metric'],
                      'metrics': fxlms_results[label]['metrics']},
            'DL_miconly': {'nr_db': dl_results[label]['nr_db'],
                          'convergence_time': dl_results[label]['convergence_time'],
                          'band_nr': dl_results[label]['band_nr'],
                          'selected_metric': dl_results[label]['selected_metric'],
                          'metrics': dl_results[label]['metrics']},
        }
    if dl_test_aggregate is not None:
        save_results['dl_miconly_test_aggregate'] = dl_test_aggregate

    with open(os.path.join(output_dir, 'baseline_results.json'), 'w') as f:
        json.dump(save_results, f, indent=2)

    print(f"\nBaseline experiment complete. Results saved to {output_dir}/")
    return save_results
