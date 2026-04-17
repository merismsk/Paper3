"""Ablation study: systematic removal of components to validate contributions."""
import os
import json
import copy

from ..utils.seed import set_seed
from ..simulation.environment import ANCEnvironment
from ..models.fusion import FusedANCModel
from ..training.trainer import ANCTrainer
from ..utils.plotting import plot_nr_bar_chart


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
    """Run ablation studies."""
    set_seed(config['simulation']['seed'])
    eval_settings = _resolve_evaluation_settings(config)
    primary_metric = eval_settings['primary_metric']

    output_dir = os.path.join(config['experiment']['output_dir'], 'ablation')
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    results = {
        'metadata': {
            'primary_metric': primary_metric,
            'report_metrics': eval_settings['report_metrics'],
            'eval_seed': eval_settings['eval_seed'],
        },
        'ablations': {},
    }

    print(f"Evaluation primary metric: {primary_metric}")
    print(f"Evaluation metrics reported: {', '.join(eval_settings['report_metrics'])}")
    print(f"Evaluation seed: {eval_settings['eval_seed']}")

    # ---- Ablation 1: Fusion method comparison ----
    print("=" * 60)
    print("Ablation 1: Fusion Method Comparison")
    print("=" * 60)
    fusion_methods = ['concat', 'learnable', 'attention']
    fusion_payload = _run_fusion_ablation(config, fusion_methods, eval_settings)
    fusion_results = fusion_payload['scenarios']
    results['ablations']['fusion_method'] = fusion_results

    # ---- Ablation 2: Controller architecture ----
    print("\n" + "=" * 60)
    print("Ablation 2: Controller Architecture (MLP vs CNN)")
    print("=" * 60)
    ctrl_payload = _run_controller_ablation(config, eval_settings)
    results['ablations']['controller'] = ctrl_payload['scenarios']

    # ---- Ablation 3: Filter order ----
    print("\n" + "=" * 60)
    print("Ablation 3: Filter Order (Window Size)")
    print("=" * 60)
    filter_orders = [32, 64, 128]
    filter_payload = _run_filter_order_ablation(config, filter_orders, eval_settings)
    results['ablations']['filter_order'] = filter_payload['scenarios']

    # ---- Ablation 4: Number of attention heads ----
    print("\n" + "=" * 60)
    print("Ablation 4: Attention Heads")
    print("=" * 60)
    head_counts = [1, 2, 4, 8]
    head_payload = _run_heads_ablation(config, head_counts, eval_settings)
    results['ablations']['attention_heads'] = head_payload['scenarios']

    test_aggregate = {}
    for key, payload in {
        'fusion_method': fusion_payload,
        'controller': ctrl_payload,
        'filter_order': filter_payload,
        'attention_heads': head_payload,
    }.items():
        if payload['test_aggregate']:
            test_aggregate[key] = payload['test_aggregate']
    if test_aggregate:
        results['test_aggregate'] = test_aggregate

    # ---- Save all results ----
    with open(os.path.join(output_dir, 'ablation_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # Plot fusion method ablation
    if fusion_results:
        fusion_plot_data = {
            scenario_label: {
                method_name: method_metrics['nr_db']
                for method_name, method_metrics in methods.items()
            }
            for scenario_label, methods in fusion_results.items()
        }
        plot_nr_bar_chart(
            fusion_plot_data, os.path.join(fig_dir, 'ablation_fusion_method.png'),
            title=f'Ablation: Fusion Method ({primary_metric})'
        )

    print(f"\nAblation study complete. Results saved to {output_dir}/")
    return results


def _train_and_evaluate(config: dict, eval_settings: dict, label: str = "model") -> dict:
    """Helper: train a model and evaluate on all scenarios."""
    env = ANCEnvironment(config)
    model = FusedANCModel(config)
    trainer = ANCTrainer(model, env, config)

    train_loader, val_loader, test_scenarios = trainer.generate_training_data(
        num_scenarios=config['training'].get('num_scenarios', 200)  # Fewer for ablation speed
    )
    trainer.train(train_loader, val_loader)

    scenarios_cfg = config['experiment'].get('noise_scenarios', [
        {'type': 'sine', 'frequencies': [100, 200], 'label': 'stationary'},
        {'type': 'non_stationary', 'frequencies': [100, 200, 400], 'label': 'non_stationary'},
        {'type': 'mixed', 'frequencies': [50, 80], 'snr_db': 10, 'label': 'vibration_heavy'},
    ])

    eval_results = {}
    primary_metric = eval_settings['primary_metric']
    report_metrics = eval_settings['report_metrics']
    eval_seed = eval_settings['eval_seed']

    for sc in scenarios_cfg:
        scenario = env.generate_scenario(
            noise_type=sc['type'], frequencies=sc.get('frequencies'),
            snr_db=sc.get('snr_db'), seed=eval_seed,
        )
        result = trainer.evaluate_online(scenario)
        selected_metric = _select_metric(result['metrics'], primary_metric)
        selected_metrics = result['metrics'][selected_metric]
        eval_results[sc['label']] = {
            'nr_db': selected_metrics['nr_db'],
            'selected_metric': selected_metric,
            'metrics': result['metrics'],
        }
        metric_str = " | ".join(
            f"{metric_name} NR = {result['metrics'][metric_name]['nr_db']:.2f} dB"
            for metric_name in report_metrics
            if metric_name in result['metrics']
        )
        print(f"  {label} [{sc['label']}]: {metric_str}")

    test_aggregate = None
    if eval_settings['report_test_aggregate'] and test_scenarios:
        test_aggregate = trainer.evaluate_scenarios(test_scenarios)
        print(f"  {label} held-out aggregate:")
        for metric_name, stats in test_aggregate.get('metrics', {}).items():
            print(f"    {metric_name}: NR mean = {stats['nr_db_mean']:.2f} +/- {stats['nr_db_std']:.2f} dB")

    return {
        'scenarios': eval_results,
        'test_aggregate': test_aggregate,
    }


def _run_fusion_ablation(config: dict, methods: list, eval_settings: dict) -> dict:
    """Compare different fusion methods with same controller."""
    results = {}
    test_aggregate = {}
    for method in methods:
        print(f"\n  Training fusion={method}...")
        cfg = copy.deepcopy(config)
        cfg['model']['type'] = f'fusion_{method}'
        cfg['model']['fusion']['method'] = method
        cfg['experiment']['output_dir'] = os.path.join(
            config['experiment']['output_dir'], 'ablation', f'fusion_{method}'
        )
        os.makedirs(cfg['experiment']['output_dir'], exist_ok=True)
        eval_payload = _train_and_evaluate(cfg, eval_settings, f"Fusion({method})")
        for scenario_label, metric_payload in eval_payload['scenarios'].items():
            results.setdefault(scenario_label, {})[f'Fusion({method})'] = metric_payload
        if eval_payload['test_aggregate'] is not None:
            test_aggregate[f'Fusion({method})'] = eval_payload['test_aggregate']
    return {
        'scenarios': results,
        'test_aggregate': test_aggregate,
    }


def _run_controller_ablation(config: dict, eval_settings: dict) -> dict:
    """Compare MLP vs CNN controller."""
    results = {}
    test_aggregate = {}
    for ctrl_type in ['mlp', 'cnn']:
        print(f"\n  Training controller={ctrl_type}...")
        cfg = copy.deepcopy(config)
        cfg['model']['type'] = 'fusion_attention'
        cfg['model']['controller']['type'] = ctrl_type
        cfg['experiment']['output_dir'] = os.path.join(
            config['experiment']['output_dir'], 'ablation', f'ctrl_{ctrl_type}'
        )
        os.makedirs(cfg['experiment']['output_dir'], exist_ok=True)
        eval_payload = _train_and_evaluate(cfg, eval_settings, f"Controller({ctrl_type})")
        for scenario_label, metric_payload in eval_payload['scenarios'].items():
            results.setdefault(scenario_label, {})[ctrl_type.upper()] = metric_payload
        if eval_payload['test_aggregate'] is not None:
            test_aggregate[ctrl_type.upper()] = eval_payload['test_aggregate']
    return {
        'scenarios': results,
        'test_aggregate': test_aggregate,
    }


def _run_filter_order_ablation(config: dict, orders: list, eval_settings: dict) -> dict:
    """Compare different filter orders / window sizes."""
    results = {}
    test_aggregate = {}
    for order in orders:
        print(f"\n  Training filter_order={order}...")
        cfg = copy.deepcopy(config)
        cfg['model']['filter_order'] = order
        cfg['model']['type'] = 'fusion_attention'
        cfg['experiment']['output_dir'] = os.path.join(
            config['experiment']['output_dir'], 'ablation', f'order_{order}'
        )
        os.makedirs(cfg['experiment']['output_dir'], exist_ok=True)
        eval_payload = _train_and_evaluate(cfg, eval_settings, f"Order({order})")
        key = f'Order={order}'
        for scenario_label, metric_payload in eval_payload['scenarios'].items():
            results.setdefault(scenario_label, {})[key] = metric_payload
        if eval_payload['test_aggregate'] is not None:
            test_aggregate[key] = eval_payload['test_aggregate']
    return {
        'scenarios': results,
        'test_aggregate': test_aggregate,
    }


def _run_heads_ablation(config: dict, head_counts: list, eval_settings: dict) -> dict:
    """Compare different numbers of attention heads."""
    results = {}
    test_aggregate = {}
    for heads in head_counts:
        print(f"\n  Training num_heads={heads}...")
        cfg = copy.deepcopy(config)
        cfg['model']['type'] = 'fusion_attention'
        cfg['model']['fusion']['num_heads'] = heads
        # embed_dim must be divisible by num_heads
        embed_dim = cfg['model']['fusion'].get('embed_dim', 64)
        if embed_dim % heads != 0:
            cfg['model']['fusion']['embed_dim'] = heads * (embed_dim // heads or 1)
        cfg['experiment']['output_dir'] = os.path.join(
            config['experiment']['output_dir'], 'ablation', f'heads_{heads}'
        )
        os.makedirs(cfg['experiment']['output_dir'], exist_ok=True)
        eval_payload = _train_and_evaluate(cfg, eval_settings, f"Heads({heads})")
        key = f'Heads={heads}'
        for scenario_label, metric_payload in eval_payload['scenarios'].items():
            results.setdefault(scenario_label, {})[key] = metric_payload
        if eval_payload['test_aggregate'] is not None:
            test_aggregate[key] = eval_payload['test_aggregate']
    return {
        'scenarios': results,
        'test_aggregate': test_aggregate,
    }
