import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from ..simulation.environment import ANCEnvironment
from ..simulation.paths import apply_path
from ..models.fusion import FusedANCModel
from ..training.loss import SecondaryPathLoss
from ..training.metrics import noise_reduction_db, convergence_time, frequency_band_nr


class ANCChunkDataset(torch.utils.data.Dataset):
    def __init__(self, scenarios, filter_order, chunk_size=512, chunk_stride=4096):
        self.filter_order = filter_order
        self.chunk_size = chunk_size
        self.chunk_stride = chunk_stride
        self.audio = [sc['reference_mic'] for sc in scenarios]
        self.accel = [sc['reference_accel'] for sc in scenarios]
        self.dist = [sc['disturbance'] for sc in scenarios]

        self.num_scenarios = len(scenarios)
        if self.num_scenarios > 0:
            self.seq_len = len(self.audio[0])
            self.max_start = self.seq_len - self.filter_order - self.chunk_size
            self.num_chunks = max(1, self.max_start // self.chunk_stride)
            self.total_len = self.num_scenarios * self.num_chunks
        else:
            self.total_len = 0

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        scenario_idx = idx // self.num_chunks
        chunk_idx = idx % self.num_chunks

        s_idx = chunk_idx * self.chunk_stride
        e_idx = s_idx + self.filter_order + self.chunk_size - 1

        x = self.audio[scenario_idx][s_idx:e_idx]
        a = self.accel[scenario_idx][s_idx:e_idx]
        d = self.dist[scenario_idx][s_idx + self.filter_order : e_idx + 1]

        x_wins = np.lib.stride_tricks.sliding_window_view(x, self.filter_order)
        a_wins = np.lib.stride_tricks.sliding_window_view(a, self.filter_order)

        return (torch.from_numpy(np.ascontiguousarray(x_wins)).float(),
                torch.from_numpy(np.ascontiguousarray(a_wins)).float(),
                torch.from_numpy(d.copy()).float())


class ANCTrainer:
    """Training pipeline for deep learning ANC controllers."""

    def __init__(self, model: FusedANCModel, environment: ANCEnvironment, config: dict):
        self.model = model
        self.env = environment
        self.config = config

        # Device selection: MPS (Apple Silicon) > CUDA > CPU
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device('mps')
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        print(f"  Using device: {self.device}")
        self.model.to(self.device)

        train_cfg = config['training']
        self.epochs = train_cfg['epochs']
        self.batch_size = train_cfg['batch_size']
        self.patience = train_cfg['patience']
        self.log_interval = config['experiment'].get('log_interval', 10)

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=train_cfg['lr'],
            weight_decay=train_cfg['weight_decay'],
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.epochs)

        # Secondary path loss
        s_path = torch.from_numpy(environment.secondary_path).float()
        self.criterion = SecondaryPathLoss(s_path).to(self.device)

        self.output_dir = config['experiment'].get('output_dir', 'outputs')
        os.makedirs(self.output_dir, exist_ok=True)

    def _resolve_evaluation_config(self) -> dict:
        """Resolve and sanitize evaluation settings."""
        eval_cfg = self.config.get('evaluation', {})
        primary_metric = eval_cfg.get('primary_metric', 'physical')
        if primary_metric not in ('physical', 'direct'):
            primary_metric = 'physical'

        report_metrics = eval_cfg.get('report_metrics', ['physical', 'direct'])
        if isinstance(report_metrics, str):
            report_metrics = [report_metrics]
        report_metrics = [metric for metric in report_metrics
                          if metric in ('physical', 'direct')]
        if not report_metrics:
            report_metrics = [primary_metric]
        if primary_metric not in report_metrics:
            report_metrics = [primary_metric] + report_metrics

        return {
            'primary_metric': primary_metric,
            'report_metrics': report_metrics,
        }

    def _compute_online_metric_bundle(self, disturbance: np.ndarray, error: np.ndarray,
                                      filter_order: int) -> dict:
        """Compute NR, convergence, and per-band NR for one residual."""
        active_d = disturbance[filter_order:]
        active_e = error[filter_order:]
        return {
            'nr_db': noise_reduction_db(active_d, active_e),
            'convergence_time': convergence_time(error, threshold_db=3.0, fs=self.env.fs),
            'band_nr': frequency_band_nr(active_d, active_e, self.env.fs),
        }

    def generate_training_data(self, num_scenarios: int = 500,
                               noise_type: str = None) -> tuple:
        """Generate windowed training data from simulated scenarios."""
        train_cfg = self.config['training']
        train_ratio = train_cfg.get('train_ratio', 0.7)
        val_ratio = train_cfg.get('val_ratio', 0.15)

        train_count = int(num_scenarios * train_ratio)
        val_count = int(num_scenarios * val_ratio)

        train_scenarios = []
        val_scenarios = []
        test_scenarios = []

        scenarios_cfg = self.config['experiment'].get('noise_scenarios', [])

        for i in range(num_scenarios):
            if scenarios_cfg:
                sc = scenarios_cfg[i % len(scenarios_cfg)]
                scenario = self.env.generate_scenario(
                    noise_type=sc['type'], frequencies=sc.get('frequencies'),
                    snr_db=sc.get('snr_db'), seed=i + 1000)
            else:
                scenario = self.env.generate_scenario(noise_type=noise_type, seed=i + 1000)

            if (i + 1) % 20 == 0 or i == 0:
                print(f"  Generated {i+1}/{num_scenarios} scenarios...")

            if i < train_count:
                train_scenarios.append(scenario)
            elif i < train_count + val_count:
                val_scenarios.append(scenario)
            else:
                test_scenarios.append(scenario)

        filter_order = self.config['model']['filter_order']
        chunk_size = train_cfg.get('chunk_size', 512)
        chunk_stride = train_cfg.get('chunk_stride', 4096)
        num_workers = max(0, int(train_cfg.get('num_workers', 0)))
        persistent_workers = bool(train_cfg.get('persistent_workers', False)) and num_workers > 0

        def make_loader(scenarios, shuffle=True):
            if not scenarios:
                return None
            dataset = ANCChunkDataset(scenarios, filter_order,
                                      chunk_size=chunk_size, chunk_stride=chunk_stride)
            return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle,
                              num_workers=num_workers,
                              persistent_workers=persistent_workers)

        train_loader = make_loader(train_scenarios, shuffle=True)
        val_loader = make_loader(val_scenarios, shuffle=False)

        return train_loader, val_loader, test_scenarios

    def train_epoch(self, dataloader: DataLoader) -> dict:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for audio, accel, dist in dataloader:
            B, C, F_dim = audio.shape
            audio = audio.view(B * C, F_dim).to(self.device)
            accel = accel.view(B * C, F_dim).to(self.device)
            dist = dist.to(self.device)

            self.optimizer.zero_grad()
            y_pred, _ = self.model(audio, accel)
            y_pred = y_pred.view(B, C)
            loss = self.criterion(y_pred, dist)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return {'train_loss': total_loss / max(num_batches, 1)}

    def evaluate(self, dataloader: DataLoader) -> dict:
        """Evaluate on validation data."""
        self.model.eval()
        total_loss = 0.0
        all_y_filtered = []
        all_d = []
        num_batches = 0

        with torch.no_grad():
            for audio, accel, dist in dataloader:
                B, C, F_dim = audio.shape
                audio = audio.view(B * C, F_dim).to(self.device)
                accel = accel.view(B * C, F_dim).to(self.device)
                dist = dist.to(self.device)

                y_pred, _ = self.model(audio, accel)
                y_pred = y_pred.view(B, C)
                loss = self.criterion(y_pred, dist)
                total_loss += loss.item()
                num_batches += 1

                # Match validation NR with physical ANC objective: e = d - S*y
                y_3d = y_pred.unsqueeze(1)
                y_filtered = torch.nn.functional.conv1d(
                    y_3d, self.criterion.s_kernel, padding=self.criterion.pad_len
                )
                y_filtered = y_filtered[:, :, :y_pred.shape[1]].squeeze(1)
                all_y_filtered.append(y_filtered.cpu().numpy())
                all_d.append(dist.cpu().numpy())

        all_y = np.concatenate(all_y_filtered).flatten()
        all_d = np.concatenate(all_d).flatten()
        error = all_d - all_y
        nr = noise_reduction_db(all_d, error)

        return {
            'val_loss': total_loss / max(num_batches, 1),
            'val_nr_db': nr,
        }

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> dict:
        """Full training loop with early stopping and checkpointing."""
        history = {'train_loss': [], 'val_loss': [], 'val_nr_db': [], 'lr': []}
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(self.epochs):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader) if val_loader else {'val_loss': 0, 'val_nr_db': 0}
            self.scheduler.step()

            history['train_loss'].append(train_metrics['train_loss'])
            history['val_loss'].append(val_metrics['val_loss'])
            history['val_nr_db'].append(val_metrics['val_nr_db'])
            history['lr'].append(self.optimizer.param_groups[0]['lr'])

            if (epoch + 1) % self.log_interval == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{self.epochs} | "
                      f"Train Loss: {train_metrics['train_loss']:.6f} | "
                      f"Val Loss: {val_metrics['val_loss']:.6f} | "
                      f"Val NR: {val_metrics['val_nr_db']:.2f} dB")

            # Early stopping
            if val_metrics['val_loss'] < best_val_loss:
                best_val_loss = val_metrics['val_loss']
                patience_counter = 0
                if self.config['experiment'].get('save_checkpoints', True):
                    ckpt_path = os.path.join(self.output_dir, 'best_model.pt')
                    torch.save(self.model.state_dict(), ckpt_path)
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        # Load best model
        ckpt_path = os.path.join(self.output_dir, 'best_model.pt')
        if os.path.exists(ckpt_path):
            self.model.load_state_dict(torch.load(ckpt_path, weights_only=True))

        return history

    def evaluate_online(self, scenario: dict) -> dict:
        """Evaluate trained model with BATCHED forward pass.

        Pre-builds all reference windows, runs batched inference in chunks
        of 4096. ~100-500x faster than sample-by-sample.
        """
        self.model.eval()
        filter_order = self.config['model']['filter_order']
        d = scenario['disturbance']
        x = scenario['reference_mic']
        a = scenario['reference_accel']
        N = len(d)

        # Pre-build ALL windows at once using stride tricks (zero-copy views)
        x_windows = np.lib.stride_tricks.sliding_window_view(x, filter_order)  # (N-fo+1, fo)
        a_windows = np.lib.stride_tricks.sliding_window_view(a, filter_order)
        num_windows = x_windows.shape[0]

        y_cancel = np.zeros(N)
        all_attn_weights = []

        # Process in chunks of 4096 to avoid OOM
        eval_batch_size = 4096
        with torch.no_grad():
            for start in range(0, num_windows, eval_batch_size):
                end = min(start + eval_batch_size, num_windows)
                x_chunk = torch.from_numpy(
                    np.ascontiguousarray(x_windows[start:end])
                ).float().to(self.device)
                a_chunk = torch.from_numpy(
                    np.ascontiguousarray(a_windows[start:end])
                ).float().to(self.device)

                y_pred, attn_w = self.model(x_chunk, a_chunk)

                # Window[i] uses x[i:i+fo], predicts for position i+fo-1
                pred_start = start + filter_order - 1
                pred_end = end + filter_order - 1
                y_cancel[pred_start:pred_end] = y_pred.cpu().numpy().flatten()

                if attn_w is not None:
                    all_attn_weights.append(attn_w.cpu().numpy())

        error_physical = d - apply_path(y_cancel, scenario['secondary_path'])
        error_direct = d - y_cancel
        metric_bundle = {
            'physical': self._compute_online_metric_bundle(d, error_physical, filter_order),
            'direct': self._compute_online_metric_bundle(d, error_direct, filter_order),
        }

        eval_cfg = self._resolve_evaluation_config()
        primary_metric = eval_cfg['primary_metric']
        report_metrics = eval_cfg['report_metrics']
        reported_metrics = {
            metric_name: metric_bundle[metric_name]
            for metric_name in report_metrics
            if metric_name in metric_bundle
        }
        primary_metrics = metric_bundle[primary_metric]
        primary_error = error_physical if primary_metric == 'physical' else error_direct

        result = {
            'error': primary_error,
            'error_physical': error_physical,
            'error_direct': error_direct,
            'y_cancel': y_cancel,
            'disturbance': d,
            'primary_metric': primary_metric,
            'metrics': reported_metrics,
            # Backward-compatible aliases for single-metric consumers.
            'nr_db': primary_metrics['nr_db'],
            'convergence_time': primary_metrics['convergence_time'],
            'band_nr': primary_metrics['band_nr'],
        }
        if all_attn_weights:
            result['attn_weights'] = np.concatenate(all_attn_weights, axis=0)
        return result

    def evaluate_scenarios(self, scenarios: list) -> dict:
        """Evaluate multiple scenarios and return aggregate online metrics."""
        if not scenarios:
            return {'num_scenarios': 0, 'metrics': {}}

        per_metric = {}
        for scenario in scenarios:
            result = self.evaluate_online(scenario)
            for metric_name, metric_values in result.get('metrics', {}).items():
                bucket = per_metric.setdefault(metric_name, {
                    'nr_db': [],
                    'convergence_time': [],
                    'band_nr': {},
                })
                bucket['nr_db'].append(metric_values['nr_db'])
                bucket['convergence_time'].append(metric_values['convergence_time'])
                for band_name, band_value in metric_values['band_nr'].items():
                    bucket['band_nr'].setdefault(band_name, []).append(band_value)

        summary = {}
        for metric_name, values in per_metric.items():
            conv = np.asarray(values['convergence_time'], dtype=float)
            valid_conv = conv[conv >= 0]
            summary[metric_name] = {
                'nr_db_mean': float(np.mean(values['nr_db'])),
                'nr_db_std': float(np.std(values['nr_db'])),
                'convergence_time_mean': float(np.mean(valid_conv)) if valid_conv.size else -1.0,
                'band_nr_mean': {
                    band_name: float(np.mean(band_values))
                    for band_name, band_values in values['band_nr'].items()
                },
            }

        return {
            'num_scenarios': len(scenarios),
            'metrics': summary,
        }
