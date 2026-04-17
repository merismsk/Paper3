"""Real data loaders for BUT ReverbDB (RIRs) and DEMAND (noise)."""
import os
import glob
import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import fftconvolve


# ── Paths ────────────────────────────────────────────────────────────────────
BUT_REVERB_DIR = '/Users/manojsingh/Desktop/PhD_Desktop/data_large/BUT_ReverbDB_rel_19_06_RIR-Only'
DEMAND_DIR = '/Users/manojsingh/Desktop/PhD_Desktop/data_large/DEMAND/data'

# Rooms available in BUT ReverbDB
BUT_ROOMS = [
    'Hotel_SkalskyDvur_ConferenceRoom2',
    'Hotel_SkalskyDvur_Room112',
    'VUT_FIT_C236',
    'VUT_FIT_D105',
    'VUT_FIT_E112',
    'VUT_FIT_L207',
    'VUT_FIT_L212',
    'VUT_FIT_L227',
    'VUT_FIT_Q301',
]

# DEMAND environments grouped by category
DEMAND_ENVS = {
    'domestic':    ['DKITCHEN', 'DLIVING', 'DWASHING'],
    'nature':      ['NFIELD', 'NPARK', 'NRIVER'],
    'office':      ['OHALLWAY', 'OMEETING', 'OOFFICE'],
    'public':      ['PCAFETER', 'PRESTO', 'PSTATION'],
    'social':      ['SCAFE', 'SPSQUARE', 'STRAFFIC'],
    'transport':   ['TBUS', 'TCAR', 'TMETRO'],
}
ALL_DEMAND_ENVS = [env for envs in DEMAND_ENVS.values() for env in envs]


# ── BUT ReverbDB RIR Loader ─────────────────────────────────────────────────

def load_rir(wav_path: str, max_len: int = 4096) -> np.ndarray:
    """Load a Room Impulse Response from wav file.

    Args:
        wav_path: Path to RIR wav file.
        max_len: Truncate RIR to this length (samples). Longer tails are
                 mostly noise and slow down convolution.
    Returns:
        Normalized RIR as float64 array.
    """
    sr, data = wav.read(wav_path)
    data = data.astype(np.float64)
    # Normalize to [-1, 1] range
    peak = np.max(np.abs(data))
    if peak > 0:
        data = data / peak

    # Truncate to max_len
    if len(data) > max_len:
        data = data[:max_len]

    # Normalize energy
    energy = np.sqrt(np.sum(data ** 2))
    if energy > 0:
        data = data / energy
    return data


def extract_early_rir(rir: np.ndarray, max_taps: int = 128) -> np.ndarray:
    """Extract the early part of an RIR (direct sound + early reflections).

    For ANC simulation, we only need the early part of the RIR.
    The late reverberation tail makes the cancellation problem intractable
    for short adaptive filters.

    Args:
        rir: Full RIR array.
        max_taps: Maximum length to keep.
    Returns:
        Truncated and re-normalized RIR.
    """
    # Find the peak (direct sound arrival)
    peak_idx = np.argmax(np.abs(rir))
    # Keep from a few samples before peak to max_taps after
    start = max(0, peak_idx - 5)
    end = min(len(rir), start + max_taps)
    early = rir[start:end]

    # Re-normalize energy
    energy = np.sqrt(np.sum(early ** 2))
    if energy > 0:
        early = early / energy
    return early


def get_rir_paths_for_room(room: str) -> list:
    """Get all RIR file paths for a given room."""
    room_dir = os.path.join(BUT_REVERB_DIR, room)
    return sorted(glob.glob(os.path.join(room_dir, '**/IR_sweep*.wav'), recursive=True))


def load_rir_pair(room: str, rng: np.random.Generator,
                  max_len_primary: int = 4096,
                  max_len_secondary: int = 2048) -> tuple:
    """Load a random pair of RIRs from a room for primary and secondary paths.

    Uses different speaker positions to get physically different paths.
    Primary path is typically longer (noise source farther away).
    Secondary path is shorter (speaker close to error mic).

    Returns:
        (primary_rir, secondary_rir) as numpy arrays.
    """
    rir_paths = get_rir_paths_for_room(room)
    if len(rir_paths) < 2:
        raise ValueError(f"Room {room} has fewer than 2 RIRs")

    # Pick two different RIRs
    indices = rng.choice(len(rir_paths), size=2, replace=False)
    primary = load_rir(rir_paths[indices[0]], max_len=max_len_primary)
    secondary = load_rir(rir_paths[indices[1]], max_len=max_len_secondary)
    return primary, secondary


# ── DEMAND Noise Loader ──────────────────────────────────────────────────────

def load_demand_clip(env_name: str, duration: float = 2.0,
                     offset: float = None, channel: int = 1,
                     target_fs: int = 16000,
                     rng: np.random.Generator = None) -> np.ndarray:
    """Load a noise clip from a DEMAND environment.

    Args:
        env_name: Environment name (e.g. 'DKITCHEN').
        duration: Clip duration in seconds.
        offset: Start offset in seconds. If None, random offset.
        channel: Channel number (1-16).
        target_fs: Target sample rate.
        rng: Random generator for random offset.
    Returns:
        Float64 array normalized to [-0.5, 0.5] range.
    """
    wav_path = os.path.join(DEMAND_DIR, env_name, f'ch{channel:02d}.wav')
    sr, data = wav.read(wav_path)
    data = data.astype(np.float64) / 32768.0  # int16 -> float

    total_samples = len(data)
    clip_samples = int(duration * sr)

    if offset is None:
        if rng is None:
            rng = np.random.default_rng()
        max_offset = total_samples - clip_samples
        start = rng.integers(0, max(1, max_offset))
    else:
        start = int(offset * sr)

    clip = data[start:start + clip_samples]

    # Normalize
    peak = np.max(np.abs(clip))
    if peak > 0:
        clip = clip / peak * 0.5
    return clip


def load_demand_multichannel(env_name: str, channels: list = None,
                             duration: float = 2.0, offset: float = None,
                             rng: np.random.Generator = None) -> dict:
    """Load multiple channels from a DEMAND environment.

    Different channels capture the same scene from different mic positions,
    providing physically different reference signals.

    Args:
        env_name: Environment name.
        channels: List of channel numbers. Default [1, 2].
        duration: Duration in seconds.
        offset: Start offset. If None, random.
        rng: Random generator.
    Returns:
        Dict mapping channel number to signal array.
    """
    if channels is None:
        channels = [1, 2]
    if rng is None:
        rng = np.random.default_rng()

    # Use same offset for all channels (same time segment)
    if offset is None:
        sr = 16000
        total = 300 * sr  # DEMAND files are 300s
        clip_len = int(duration * sr)
        offset_samples = rng.integers(0, max(1, total - clip_len))
        offset = offset_samples / sr

    signals = {}
    for ch in channels:
        signals[ch] = load_demand_clip(env_name, duration, offset, ch, rng=rng)
    return signals


# ── Scenario Builder ─────────────────────────────────────────────────────────

def build_real_scenario(noise: np.ndarray, primary_rir: np.ndarray,
                        secondary_rir: np.ndarray,
                        reference_noise: np.ndarray = None,
                        accel_proxy: np.ndarray = None,
                        sensor_config: dict = None,
                        rng: np.random.Generator = None) -> dict:
    """Build an ANC scenario using real noise and real RIRs.

    Args:
        noise: Source noise signal (from DEMAND).
        primary_rir: Primary path RIR (from BUT ReverbDB).
        secondary_rir: Secondary path RIR (from BUT ReverbDB).
        reference_noise: Optional separate reference signal (different mic/channel).
        accel_proxy: Optional real signal from a distant mic as accelerometer proxy.
                    If None, falls back to lowpass-filtered noise.
        sensor_config: Dict with mic_noise_std, accel_noise_std, etc.
        rng: Random generator.
    """
    if rng is None:
        rng = np.random.default_rng()
    if sensor_config is None:
        sensor_config = {
            'mic_noise_std': 0.01,
            'accel_noise_std': 0.02,
            'accel_lowpass_cutoff': 500,
            'vibration_coupling': 0.3,
        }

    N = len(noise)
    # Disturbance: noise convolved through primary path
    disturbance = fftconvolve(noise, primary_rir, mode='full')[:N]

    # Reference mic: separate channel or noise + sensor noise
    if reference_noise is not None:
        reference_mic = reference_noise + sensor_config['mic_noise_std'] * rng.standard_normal(N)
    else:
        reference_mic = noise + sensor_config['mic_noise_std'] * rng.standard_normal(N)

    # Accelerometer reference: use real distant-mic signal if available
    if accel_proxy is not None:
        # Real multi-channel: distant mic captures different spatial/freq content
        # Add light lowpass to simulate accelerometer frequency response
        from .sensors import AccelerometerSensor
        accel_sensor = AccelerometerSensor(
            sensor_config['accel_noise_std'],
            sensor_config['accel_lowpass_cutoff'],
            16000,
            vibration_coupling=0.0,  # No coupling — the signal is already real
            rng=rng,
        )
        reference_accel = accel_sensor.observe(accel_proxy, vibration_signal=accel_proxy)
    else:
        # Fallback: synthetic accelerometer from lowpass-filtered noise
        from .sensors import AccelerometerSensor
        accel_sensor = AccelerometerSensor(
            sensor_config['accel_noise_std'],
            sensor_config['accel_lowpass_cutoff'],
            16000,
            sensor_config['vibration_coupling'],
            rng,
        )
        reference_accel = accel_sensor.observe(noise)

    # Truncate secondary RIR for S_hat estimate (slightly shorter)
    s_hat = secondary_rir.copy()

    # Ensure all signals have exactly the same length
    min_len = min(len(noise), len(disturbance), len(reference_mic), len(reference_accel))
    return {
        'noise_source': noise[:min_len],
        'disturbance': disturbance[:min_len],
        'reference_mic': reference_mic[:min_len],
        'reference_accel': reference_accel[:min_len],
        'primary_path': primary_rir,
        'secondary_path': secondary_rir,
        'secondary_path_estimate': s_hat,
    }


# ── Dataset Generator ────────────────────────────────────────────────────────

class RealDataGenerator:
    """Generates ANC training scenarios from real DEMAND noise + BUT ReverbDB RIRs.

    Each scenario combines:
    - A random DEMAND noise clip
    - A random BUT ReverbDB RIR pair (primary + secondary paths)
    - Two DEMAND channels as reference mic and accelerometer proxy
    """

    def __init__(self, config: dict, demand_envs: list = None,
                 but_rooms: list = None, seed: int = 42):
        self.config = config
        self.fs = config['simulation']['fs']
        self.duration = config['simulation']['duration']
        self.sensor_config = config['simulation']['sensors']
        self.rng = np.random.default_rng(seed)

        self.demand_envs = demand_envs or ALL_DEMAND_ENVS
        self.but_rooms = but_rooms or BUT_ROOMS

        # Pre-load RIR paths per room for fast access
        self.rir_paths = {}
        for room in self.but_rooms:
            paths = get_rir_paths_for_room(room)
            if len(paths) >= 2:
                self.rir_paths[room] = paths

        if not self.rir_paths:
            raise RuntimeError("No rooms with >= 2 RIRs found in BUT ReverbDB")

        print(f"RealDataGenerator: {len(self.demand_envs)} DEMAND envs, "
              f"{len(self.rir_paths)} BUT rooms")

    def generate_scenario(self, seed: int = None) -> dict:
        """Generate one scenario with real noise and real early-RIRs.

        Uses only the early part of real RIRs (direct sound + early reflections)
        to keep the ANC problem tractable for short adaptive filters.
        DEMAND noise provides realistic noise characteristics.
        """
        rng = np.random.default_rng(seed) if seed is not None else self.rng

        # Pick random DEMAND environment and 3 channels:
        # ch1 = noise source, ch2 = reference mic (nearby), ch10 = accel proxy (distant)
        # Distant channels capture different spatial/frequency content,
        # providing genuinely complementary information for multi-modal fusion.
        env = rng.choice(self.demand_envs)
        mic_ch = int(rng.choice([1, 2, 3]))
        ref_ch = int(rng.choice([4, 5, 6]))
        accel_ch = int(rng.choice([10, 11, 12, 13]))  # distant mics
        channels = load_demand_multichannel(
            env, channels=[mic_ch, ref_ch, accel_ch],
            duration=self.duration, rng=rng
        )
        noise = channels[mic_ch]            # noise source
        reference_noise = channels[ref_ch]   # nearby reference mic
        accel_proxy = channels[accel_ch]     # distant mic as accelerometer proxy

        # Pick random room and RIR pair
        room = rng.choice(list(self.rir_paths.keys()))
        room_rirs = self.rir_paths[room]
        idx = rng.choice(len(room_rirs), size=2, replace=False)

        # Use EARLY RIRs only — direct sound + early reflections
        # Primary path: slightly longer (noise source farther from error mic)
        full_primary = load_rir(room_rirs[idx[0]], max_len=4096)
        primary_rir = extract_early_rir(full_primary, max_taps=128)

        # Secondary path: shorter (speaker close to error mic)
        full_secondary = load_rir(room_rirs[idx[1]], max_len=4096)
        secondary_rir = extract_early_rir(full_secondary, max_taps=64)

        return build_real_scenario(
            noise, primary_rir, secondary_rir,
            reference_noise=reference_noise,
            accel_proxy=accel_proxy,
            sensor_config=self.sensor_config,
            rng=rng,
        )

    def generate_scenarios(self, num_scenarios: int) -> list:
        """Generate multiple scenarios."""
        scenarios = []
        for i in range(num_scenarios):
            if (i + 1) % 20 == 0 or i == 0:
                print(f"  Generated {i+1}/{num_scenarios} real scenarios...")
            scenarios.append(self.generate_scenario(seed=i + 5000))
        return scenarios
