import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def set_ieee_style():
    """Set matplotlib parameters for IEEE-quality figures."""
    plt.rcParams.update({
        'figure.figsize': (3.5, 2.5),
        'font.size': 8,
        'font.family': 'serif',
        'axes.labelsize': 9,
        'axes.titlesize': 9,
        'legend.fontsize': 7,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'lines.linewidth': 1.0,
        'lines.markersize': 4,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
    })


def plot_convergence_curves(histories: dict, output_path: str, title: str = "Convergence"):
    """Plot error convergence curves for multiple methods.

    Args:
        histories: Dict of {method_name: error_signal_array}.
        output_path: Path to save the figure.
        title: Plot title.
    """
    set_ieee_style()
    fig, ax = plt.subplots()
    for name, error in histories.items():
        # Compute running power in dB
        window = 256
        N = len(error)
        if N < window:
            continue
        power = np.array([np.mean(error[i:i+window]**2) for i in range(0, N - window, window // 2)])
        power_db = 10 * np.log10(power + 1e-10)
        time_axis = np.arange(len(power_db)) * (window // 2)
        ax.plot(time_axis, power_db, label=name)

    ax.set_xlabel('Sample')
    ax.set_ylabel('Error Power (dB)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(output_path)
    plt.close(fig)


def plot_nr_bar_chart(results: dict, output_path: str, title: str = "Noise Reduction"):
    """Grouped bar chart of NR(dB) per method and scenario.

    Args:
        results: Dict of {scenario: {method: nr_db}}.
        output_path: Path to save.
    """
    set_ieee_style()
    scenarios = list(results.keys())
    methods = list(results[scenarios[0]].keys())
    x = np.arange(len(scenarios))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(7, 3))
    for i, method in enumerate(methods):
        values = [results[s][method] for s in scenarios]
        ax.bar(x + i * width, values, width, label=method)

    ax.set_xlabel('Noise Scenario')
    ax.set_ylabel('Noise Reduction (dB)')
    ax.set_title(title)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(scenarios, rotation=15, ha='right')
    ax.legend(loc='upper left', fontsize=6)
    ax.grid(True, axis='y', alpha=0.3)
    fig.savefig(output_path)
    plt.close(fig)


def plot_attention_weights(attn_data: dict, output_path: str):
    """Heatmap of attention weights per noise scenario.

    Args:
        attn_data: Dict of {scenario: np.ndarray of shape (N, num_heads, 2, 2)}.
                   We extract the average attention from audio->accel and accel->audio.
        output_path: Path to save.
    """
    set_ieee_style()
    scenarios = list(attn_data.keys())
    # Average attention weights: extract [0,1] (audio attends to accel) and [1,0] (accel attends to audio)
    audio_to_accel = []
    accel_to_audio = []
    for s in scenarios:
        w = attn_data[s]  # (N, num_heads, 2, 2)
        avg_w = w.mean(axis=(0, 1))  # (2, 2)
        audio_to_accel.append(avg_w[0, 1])
        accel_to_audio.append(avg_w[1, 0])

    fig, ax = plt.subplots(figsize=(5, 3))
    x = np.arange(len(scenarios))
    width = 0.35
    ax.bar(x - width/2, audio_to_accel, width, label='Audio -> Accel', color='steelblue')
    ax.bar(x + width/2, accel_to_audio, width, label='Accel -> Audio', color='coral')
    ax.set_xlabel('Noise Scenario')
    ax.set_ylabel('Attention Weight')
    ax.set_title('Cross-Modal Attention Weights')
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=15, ha='right')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    fig.savefig(output_path)
    plt.close(fig)


def plot_frequency_band_nr(band_results: dict, output_path: str):
    """Per-frequency-band NR comparison across methods.

    Args:
        band_results: Dict of {method: {band_label: nr_db}}.
        output_path: Path to save.
    """
    set_ieee_style()
    methods = list(band_results.keys())
    bands = list(band_results[methods[0]].keys())
    x = np.arange(len(bands))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(5, 3))
    for i, method in enumerate(methods):
        values = [band_results[method][b] for b in bands]
        ax.bar(x + i * width, values, width, label=method)

    ax.set_xlabel('Frequency Band')
    ax.set_ylabel('Noise Reduction (dB)')
    ax.set_title('Per-Band Noise Reduction')
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(bands)
    ax.legend(fontsize=6)
    ax.grid(True, axis='y', alpha=0.3)
    fig.savefig(output_path)
    plt.close(fig)


def plot_signals(signals: dict, fs: int, output_path: str, title: str = "Signals"):
    """Plot time-domain signals."""
    set_ieee_style()
    n_signals = len(signals)
    fig, axes = plt.subplots(n_signals, 1, figsize=(7, 1.5 * n_signals), sharex=True)
    if n_signals == 1:
        axes = [axes]

    for ax, (name, signal) in zip(axes, signals.items()):
        t = np.arange(len(signal)) / fs
        ax.plot(t, signal, linewidth=0.5)
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time (s)')
    axes[0].set_title(title)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
