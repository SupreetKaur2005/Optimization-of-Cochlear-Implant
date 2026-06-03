# -*- coding: utf-8 -*-
"""
Pipeline 2: Standard Cochlear-Implant (CI) Baseline Encoding
=============================================================
Simulates conventional clinical CI speech processing (CIS strategy).

Establishes a realistic degraded-hearing baseline by applying:
    1. Pre-emphasis (α = 0.95 high-pass filter)
    2. Framing  (25 ms window / 10 ms hop)
    3. Channelization  (16 log/Mel-spaced FIR bandpass filters)
    4. Envelope Extraction  (full-wave rectification + 400 Hz LPF)
    5. Dynamic Range Compression  (power-law, γ = 0.4)
    6. Electrodogram Generation  (C × T matrix, analogous to spectrogram)

Directory structure expected (identical to Pipeline 1):
    TIMIT/
    ├── TRAIN/
    │   └── DR1/MXXX/SA1.WAV, SA1.TXT ...
    └── TEST/
        └── ...

Usage:
    python pipeline2_ci_baseline.py --timit_root /path/to/TIMIT --output_dir /path/to/output
"""

import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, lfilter, firwin, sosfilt, sosfiltfilt
from tqdm import tqdm


# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  (matches spec + consistent with Pipeline 1 temporal params)
# ──────────────────────────────────────────────────────────────────────────────
CONFIG = {
    # ── Audio ──────────────────────────────────────────────────────────────────
    "sr":               16_000,   # sampling rate (Hz)

    # ── Framing  (consistent with Pipeline 1 for temporal alignment) ───────────
    "win_length":       400,      # 25 ms frame  @ 16 kHz
    "hop_length":       160,      # 10 ms hop    @ 16 kHz

    # ── Pre-emphasis ───────────────────────────────────────────────────────────
    "pre_emph_alpha":   0.95,     # y[n] = x[n] − α·x[n−1]

    # ── Channelization (filterbank) ────────────────────────────────────────────
    "n_channels":       16,       # recommended (clinical range 8–22)
    "fmin":             100,      # Hz  — lowest electrode centre freq
    "fmax":             8_000,    # Hz  — highest electrode centre freq (Nyquist)
    "filter_order":     4,        # IIR Butterworth order per channel

    # ── Envelope extraction ────────────────────────────────────────────────────
    "env_lp_cutoff":    400,      # Hz  — low-pass cutoff (200–400 Hz typical)
    "env_lp_order":     4,        # IIR Butterworth order for LP filter

    # ── Dynamic range compression ──────────────────────────────────────────────
    "gamma":            0.4,      # power-law exponent (0.3–0.6 typical)
}


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1  Pre-emphasis
# ──────────────────────────────────────────────────────────────────────────────

def apply_pre_emphasis(y: np.ndarray, alpha: float = 0.95) -> np.ndarray:
    """
    Apply first-order high-pass pre-emphasis filter.

        y[n] = x[n] − α · x[n−1]

    Compensates for spectral tilt and improves high-frequency feature clarity.
    """
    return np.append(y[0], y[1:] - alpha * y[:-1])


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2  Channelization  (log/Mel-spaced IIR bandpass filterbank)
# ──────────────────────────────────────────────────────────────────────────────

def mel_to_hz(m: np.ndarray) -> np.ndarray:
    """HTK Mel → Hz conversion."""
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def hz_to_mel(f: np.ndarray) -> np.ndarray:
    """HTK Hz → Mel conversion."""
    return 2595.0 * np.log10(1.0 + f / 700.0)


def build_mel_filterbank(n_channels: int, fmin: float, fmax: float,
                          sr: int, order: int):
    """
    Build a bank of IIR Butterworth bandpass filters whose centre frequencies
    are evenly spaced on the Mel scale (log/Mel-spaced as specified).

    Returns
    -------
    sos_list : list of np.ndarray
        List of second-order sections (one per channel) for use with sosfilt.
    band_edges : np.ndarray, shape (n_channels, 2)
        Low and high cutoff Hz for each channel (for diagnostics).
    """
    # Create n_channels + 2 equally-spaced Mel points → n_channels bands
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_channels + 2)
    hz_points  = mel_to_hz(mel_points)     # shape: (n_channels + 2,)

    nyq = sr / 2.0
    sos_list   = []
    band_edges = np.zeros((n_channels, 2))

    for k in range(n_channels):
        lo = hz_points[k]       # lower edge of band k
        hi = hz_points[k + 2]   # upper edge of band k  (centre = hz_points[k+1])

        lo = np.clip(lo, 1.0, nyq - 1)
        hi = np.clip(hi, 2.0, nyq - 1)

        if lo >= hi:
            hi = lo + 1.0       # guard against degenerate band

        sos = butter(order, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        sos_list.append(sos)
        band_edges[k] = [lo, hi]

    return sos_list, band_edges


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3  Envelope Extraction
#         |x(t)|  followed by low-pass filter at env_lp_cutoff Hz
# ──────────────────────────────────────────────────────────────────────────────

def extract_envelope(channel_signal: np.ndarray, sr: int,
                     lp_cutoff: float, lp_order: int) -> np.ndarray:
    """
    Extract the temporal envelope of a bandpass-filtered channel signal.

        Step 1 — Full-wave rectification  :  |x(t)|
        Step 2 — Low-pass filtering       :  remove fine temporal structure,
                                              preserve slow amplitude modulations.

    Parameters
    ----------
    channel_signal : np.ndarray
        Output of one bandpass filter channel.
    sr : int
        Sampling rate.
    lp_cutoff : float
        Low-pass cutoff frequency (Hz). Typical CI range 200–400 Hz.
    lp_order : int
        IIR Butterworth order for the low-pass filter.

    Returns
    -------
    envelope : np.ndarray
        Temporal envelope (same length as input).
    """
    # Full-wave rectification
    rectified = np.abs(channel_signal)

    # Low-pass filter (using second-order sections for numerical stability)
    nyq = sr / 2.0
    sos = butter(lp_order, lp_cutoff / nyq, btype="low", output="sos")
    envelope = sosfiltfilt(sos, rectified)

    return np.clip(envelope, 0, None)   # envelopes are non-negative


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4  Dynamic Range Compression
#         y = x^γ   with  0 < γ < 1  (typical: 0.3–0.6)
# ──────────────────────────────────────────────────────────────────────────────

def compress_dynamic_range(envelope: np.ndarray, gamma: float = 0.4) -> np.ndarray:
    """
    Apply power-law amplitude compression.

        y = x^γ,   0 < γ < 1

    Maps the ~100 dB acoustic dynamic range to the narrow (~10 dB) electrical
    dynamic range of CI stimulation.

    Parameters
    ----------
    envelope : np.ndarray
        Non-negative temporal envelope array.
    gamma : float
        Compression exponent. Typical CI values: 0.3–0.6.

    Returns
    -------
    compressed : np.ndarray
        Compressed envelope, values in [0, 1].
    """
    e = np.clip(envelope, 0, None)

    # Normalise to [0, 1] before compression so x^γ is well-defined
    e_max = e.max()
    if e_max > 1e-10:
        e = e / e_max

    return e ** gamma


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5  Electrodogram Generation
#         Stack compressed envelopes → E ∈ R^(C × T)
# ──────────────────────────────────────────────────────────────────────────────

def downsample_to_frames(envelope: np.ndarray,
                          hop_length: int) -> np.ndarray:
    """
    Downsample a continuous envelope to frame-rate by taking the RMS in each
    hop window.  This makes the electrodogram temporally aligned with the
    log-Mel spectrogram from Pipeline 1.

    Returns
    -------
    frames : np.ndarray, shape (n_frames,)
    """
    n_frames = 1 + (len(envelope) - hop_length) // hop_length
    frames = np.array([
        np.sqrt(np.mean(envelope[i * hop_length: i * hop_length + hop_length] ** 2))
        for i in range(n_frames)
    ])
    return frames


def generate_electrodogram(y: np.ndarray, cfg: dict,
                            sos_list=None, band_edges=None) -> np.ndarray:
    """
    Full CI encoding pipeline for one utterance.

    Processing stages
    -----------------
    1. Pre-emphasis
    2. Bandpass filterbank  (channelization)
    3. Envelope extraction  (rectification + LPF)
    4. Dynamic range compression  (power-law)
    5. Frame-rate downsampling
    6. Stack channels → electrodogram  E ∈ R^(C × T)

    Returns
    -------
    electrodogram : np.ndarray, shape (n_channels, T)
        Simulated electrode stimulation pattern.
    """
    sr          = cfg["sr"]
    n_channels  = cfg["n_channels"]
    hop_length  = cfg["hop_length"]
    gamma       = cfg["gamma"]

    # ── 1. Pre-emphasis ──────────────────────────────────────────────────────
    y_pe = apply_pre_emphasis(y, alpha=cfg["pre_emph_alpha"])

    # ── 2. Build filterbank if not already built ─────────────────────────────
    if sos_list is None:
        sos_list, band_edges = build_mel_filterbank(
            n_channels, cfg["fmin"], cfg["fmax"], sr, cfg["filter_order"]
        )

    # ── 3–5. Per-channel processing ──────────────────────────────────────────
    channel_frames = []
    for k in range(n_channels):
        # 3a. Bandpass filter
        ch_signal = sosfiltfilt(sos_list[k], y_pe)

        # 3b. Envelope extraction (|x| + LPF)
        env = extract_envelope(ch_signal, sr,
                                lp_cutoff=cfg["env_lp_cutoff"],
                                lp_order=cfg["env_lp_order"])

        # 4. Compression
        compressed = compress_dynamic_range(env, gamma=gamma)

        # 5. Downsample to frame rate
        frames = downsample_to_frames(compressed, hop_length)
        channel_frames.append(frames)

    # ── 6. Align all channels to shortest frame count (± rounding) ───────────
    min_t = min(f.shape[0] for f in channel_frames)
    electrodogram = np.stack([f[:min_t] for f in channel_frames], axis=0)
    # shape → (C, T)

    return electrodogram


def resynthesize_noise_vocoder(y: np.ndarray, cfg: dict, sos_list: list, device: str = None) -> np.ndarray:
    """
    Resynthesizes a waveform from channel envelopes using a noise-carrier vocoder,
    ported to PyTorch (torchaudio.functional.lfilter) for reproducibility and speed.
    """
    import torch
    import torchaudio.functional as TAF

    if device is None:
        device = "cuda" if (torch.cuda.is_available() and not cfg.get("force_cpu", False)) else "cpu"
    device = torch.device(device)
    dtype = torch.float32

    # 1. Prepare inputs as PyTorch tensors
    y_pt = torch.tensor(y, dtype=dtype, device=device).unsqueeze(0) # (1, L)

    # 2. Pre-emphasis in PyTorch
    y_pe = torch.zeros_like(y_pt)
    y_pe[:, 0] = y_pt[:, 0]
    y_pe[:, 1:] = y_pt[:, 1:] - cfg["pre_emph_alpha"] * y_pt[:, :-1]

    # 3. Deterministic white noise carrier generation
    rng = np.random.default_rng(42)
    noise_np = rng.normal(0.0, 1.0, size=(1, len(y))).astype(np.float32)
    noise = torch.tensor(noise_np, dtype=dtype, device=device)

    resynthesized = torch.zeros_like(y_pe)

    # 4. Butterworth filter for envelope extraction
    nyq = cfg["sr"] / 2.0
    sos_lp = butter(cfg["env_lp_order"], cfg["env_lp_cutoff"] / nyq, btype="low", output="sos")
    sos_lp_pt = torch.tensor(sos_lp, dtype=dtype, device=device)

    # Helper for forward-backward filtering
    def sosfilt_pt(x, sos):
        if not isinstance(sos, torch.Tensor):
            sos = torch.tensor(sos, dtype=x.dtype, device=x.device)
        for i in range(sos.shape[0]):
            b = sos[i, :3]
            a = sos[i, 3:]
            x = TAF.lfilter(x, a, b)
        return x

    def sosfiltfilt_pt(x, sos):
        y_f = sosfilt_pt(x, sos)
        y_rev = torch.flip(y_f, dims=[-1])
        y_rev_f = sosfilt_pt(y_rev, sos)
        return torch.flip(y_rev_f, dims=[-1])

    for k, sos_bp_np in enumerate(sos_list):
        sos_bp = torch.tensor(sos_bp_np, dtype=dtype, device=device)

        # Bandpass filter original speech
        ch_signal = sosfiltfilt_pt(y_pe, sos_bp)

        # Extract envelope
        rectified = torch.abs(ch_signal)
        env = sosfiltfilt_pt(rectified, sos_lp_pt)
        env = torch.clamp(env, min=0.0)

        # Compress dynamic range
        env_max = env.max(dim=-1, keepdim=True).values
        compressed = torch.where(env_max > 1e-10, env / (env_max + 1e-10), env)
        compressed = torch.pow(compressed, cfg["gamma"])

        # Filter noise carrier to matching band
        noise_ch = sosfiltfilt_pt(noise, sos_bp)

        # Modulate and accumulate
        resynthesized += noise_ch * compressed

    # Normalize RMS to match original audio level
    rms_orig = torch.sqrt(torch.mean(y_pt ** 2, dim=-1, keepdim=True) + 1e-10)
    rms_resyn = torch.sqrt(torch.mean(resynthesized ** 2, dim=-1, keepdim=True) + 1e-10)
    resynthesized = resynthesized * (rms_orig / rms_resyn)

    return resynthesized.squeeze(0).cpu().numpy()


# ──────────────────────────────────────────────────────────────────────────────
# MAIN EXTRACTION  (with pre-built filterbank for efficiency)
# ──────────────────────────────────────────────────────────────────────────────

def extract_electrodogram(wav_path: str, cfg: dict = CONFIG,
                           sos_list=None, band_edges=None) -> np.ndarray:
    """
    Load a WAV file and return the CI electrodogram.

    Returns
    -------
    electrodogram : np.ndarray, shape (n_channels, T)
        Compressed channel envelopes — the CI representation of the utterance.
    """
    y, _ = librosa.load(wav_path, sr=cfg["sr"], mono=True)
    return generate_electrodogram(y, cfg, sos_list=sos_list, band_edges=band_edges)


# ──────────────────────────────────────────────────────────────────────────────
# VISUALISATION  (diagnostic plots for one sample utterance)
# ──────────────────────────────────────────────────────────────────────────────

def visualise_sample(wav_path: str, cfg: dict = CONFIG, save_dir: str = None):
    """
    Generate and display (or save) a full diagnostic figure for one utterance.

    Panel layout
    ────────────
    1. Raw waveform
    2. Pre-emphasised waveform
    3. Channel envelopes (continuous, before compression)  — all 16 overlaid
    4. Electrodogram  (C × T compressed + framed output fed to the listener model)
    """
    y, sr = librosa.load(wav_path, sr=cfg["sr"], mono=True)

    # ── Build shared filterbank ───────────────────────────────────────────────
    sos_list, band_edges = build_mel_filterbank(
        cfg["n_channels"], cfg["fmin"], cfg["fmax"], sr, cfg["filter_order"]
    )

    y_pe = apply_pre_emphasis(y, alpha=cfg["pre_emph_alpha"])

    # ── Compute continuous envelopes for visualisation ────────────────────────
    raw_envs = []
    for k in range(cfg["n_channels"]):
        ch_signal = sosfiltfilt(sos_list[k], y_pe)
        env = extract_envelope(ch_signal, sr,
                                lp_cutoff=cfg["env_lp_cutoff"],
                                lp_order=cfg["env_lp_order"])
        raw_envs.append(env)

    # ── Electrodogram (final output) ──────────────────────────────────────────
    electrodogram = generate_electrodogram(y, cfg, sos_list=sos_list)

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(5, 1, figsize=(12, 20))
    fig.suptitle(f"Pipeline 2 – CI Baseline Encoding\n{os.path.basename(wav_path)}",
                 fontsize=13)

    t_audio = np.linspace(0, len(y) / sr, len(y))

    # 1. Raw waveform
    axes[0].plot(t_audio, y, linewidth=0.5, color="steelblue")
    axes[0].set_title("Raw Speech Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    # 2. Pre-emphasised waveform
    axes[1].plot(t_audio, y_pe, linewidth=0.5, color="darkorange")
    axes[1].set_title(f"Pre-emphasised Waveform (α = {cfg['pre_emph_alpha']})")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Amplitude")

    # 3. Channel envelopes (continuous, before frame-rate downsampling)
    cmap = plt.cm.viridis(np.linspace(0, 1, cfg["n_channels"]))
    for k, env in enumerate(raw_envs):
        axes[2].plot(t_audio[:len(env)], env,
                     linewidth=0.6, alpha=0.75, color=cmap[k],
                     label=f"Ch{k+1} ({band_edges[k, 0]:.0f}–{band_edges[k, 1]:.0f} Hz)")
    axes[2].set_title(f"Channel Envelopes after Rectification + LPF "
                       f"({cfg['n_channels']} channels, cutoff={cfg['env_lp_cutoff']} Hz)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Amplitude")
    # Compact legend outside plot
    axes[2].legend(loc="upper right", fontsize=5, ncol=2,
                   framealpha=0.5, bbox_to_anchor=(1.0, 1.0))

    # 4. Electrodogram  (C × T, origin='lower' → ch0 at bottom = low freq)
    t_frames = np.arange(electrodogram.shape[1]) * cfg["hop_length"] / sr
    im = axes[3].imshow(
        electrodogram,
        aspect="auto",
        origin="lower",
        extent=[t_frames[0], t_frames[-1], 0.5, cfg["n_channels"] + 0.5],
        cmap="inferno",
        vmin=0, vmax=1,
    )
    axes[3].set_title(
        f"Electrodogram  E ∈ ℝ^{{C×T}}  "
        f"(C={cfg['n_channels']} electrodes, γ={cfg['gamma']}) — Pipeline Output"
    )
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("Electrode / Channel")
    axes[3].set_yticks(range(1, cfg["n_channels"] + 1))
    axes[3].set_yticklabels([f"E{k+1}" for k in range(cfg["n_channels"])], fontsize=7)
    fig.colorbar(im, ax=axes[3], label="Compressed Amplitude")

    # 5. Normalised log-Mel (16 channels)
    from p1_processing import extract_log_mel_from_y
    spec_cfg = {
        "sr":         cfg["sr"],
        "n_fft":      512,
        "win_length": cfg["win_length"],
        "hop_length": cfg["hop_length"],
        "n_mels":     cfg["n_channels"],
        "fmin":       cfg["fmin"],
        "fmax":       cfg["fmax"],
    }
    log_mel = extract_log_mel_from_y(y, spec_cfg)
    im4 = axes[4].imshow(
        log_mel,
        aspect="auto",
        origin="lower",
        cmap="magma",
    )
    axes[4].set_title(f"Normalised Log-Mel Spectrogram (Option A: n_mels={cfg['n_channels']})")
    axes[4].set_xlabel("Frame")
    axes[4].set_ylabel("Mel Bin")
    fig.colorbar(im4, ax=axes[4], label="Normalised dB")

    plt.tight_layout()

    if save_dir:
        out_path = os.path.join(save_dir, "sample_visualisation_p2.png")
        plt.savefig(out_path, dpi=150)
        print(f"  Saved visualisation -> {out_path}")
    else:
        plt.show()

    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# TRANSCRIPT LOADER  (case-insensitive — same as Pipeline 1)
# ──────────────────────────────────────────────────────────────────────────────

def find_transcript(wav_path: str) -> str | None:
    """
    Return the transcript string for a WAV file, handling both
    upper-case (.TXT) and lower-case (.txt) extensions safely.
    """
    base = os.path.splitext(wav_path)[0]
    for ext in (".TXT", ".txt"):
        candidate = base + ext
        if os.path.exists(candidate):
            with open(candidate, "r") as f:
                return f.read().strip()
    return None


# ──────────────────────────────────────────────────────────────────────────────
# BATCH PROCESSING
# ──────────────────────────────────────────────────────────────────────────────

def process_single_file_worker(args):
    import os
    import numpy as np
    import librosa
    import torch
    from pathlib import Path
    from p2_processing import find_transcript, generate_electrodogram, resynthesize_noise_vocoder
    from p1_processing import extract_log_mel_from_y

    torch.set_num_threads(1)
    wav_path, cfg, sos_list, band_edges, output_dir, spec_cfg, spec_cfg_p1 = args

    transcript = find_transcript(wav_path)
    if transcript is None:
        return "skipped", wav_path, None

    try:
        y, _ = librosa.load(wav_path, sr=cfg["sr"], mono=True)
        
        cfg_worker = dict(cfg)
        cfg_worker["force_cpu"] = True
        
        # 1. CI encode
        raw_elec = generate_electrodogram(y, cfg_worker, sos_list=sos_list, band_edges=band_edges)
        # 2. Resynthesize
        y_voc = resynthesize_noise_vocoder(y, cfg_worker, sos_list, device="cpu")
        # 3. Extract log-mel of vocoded speech
        electrodogram = extract_log_mel_from_y(y_voc, spec_cfg_p1)
        # Original 16-channel log_mel
        log_mel = extract_log_mel_from_y(y, spec_cfg)

        parts   = Path(wav_path).parts
        utt_id  = Path(wav_path).stem.upper()
        speaker = parts[-2] if len(parts) >= 2 else "UNK"
        dialect = parts[-3] if len(parts) >= 3 else "UNK"
        uid     = f"{dialect}_{speaker}_{utt_id}"

        np.savez_compressed(
            os.path.join(output_dir, uid + ".npz"),
            electrodogram=electrodogram,
            raw_electrodogram=raw_elec,
            log_mel=log_mel,
            transcript=np.array(transcript),
            band_edges_hz=band_edges,
        )
        return "success", wav_path, None
    except Exception as e:
        return "error", wav_path, str(e)


def process_split(split_root: str, output_dir: str, cfg: dict = CONFIG):
    """
    Walk a TIMIT split directory (TRAIN or TEST), extract CI electrodograms
    and log-Mel spectrograms for every utterance, and save compressed .npz files.
    """
    import concurrent.futures
    os.makedirs(output_dir, exist_ok=True)

    # Build the filterbank ONCE — shared across all utterances (efficiency)
    print("  Building shared Mel-spaced filterbank...")
    sos_list, band_edges = build_mel_filterbank(
        cfg["n_channels"], cfg["fmin"], cfg["fmax"],
        cfg["sr"], cfg["filter_order"]
    )
    print(f"  {cfg['n_channels']} channels | "
          f"freq range {cfg['fmin']}–{cfg['fmax']} Hz | "
          f"filter order {cfg['filter_order']}")

    # Collect all WAV files first for accurate tqdm progress
    wav_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(split_root)
        for f in files
        if f.upper().endswith(".WAV")
    ]

    if not wav_files:
        print(f"  [WARNING] No WAV files found under: {split_root}")
        return

    from p1_processing import extract_log_mel_from_y
    spec_cfg = {
        "sr":         cfg["sr"],
        "n_fft":      512,
        "win_length": cfg["win_length"],
        "hop_length": cfg["hop_length"],
        "n_mels":     cfg["n_channels"],
        "fmin":       cfg["fmin"],
        "fmax":       cfg["fmax"],
    }
    spec_cfg_p1 = {
        "sr":         cfg["sr"],
        "n_fft":      512,
        "win_length": cfg["win_length"],
        "hop_length": cfg["hop_length"],
        "n_mels":     80,
        "fmin":       0,
        "fmax":       8000,
    }

    max_workers = max(1, (os.cpu_count() or 4) - 1)
    print(f"  Processing split in parallel using {max_workers} worker processes...")

    worker_args = [
        (wav_path, cfg, sos_list, band_edges, output_dir, spec_cfg, spec_cfg_p1)
        for wav_path in wav_files
    ]

    skipped = 0
    errors  = 0
    success = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(
            executor.map(process_single_file_worker, worker_args),
            total=len(worker_args),
            desc=f"Processing {os.path.basename(split_root)}",
            unit="utt",
            dynamic_ncols=True
        ))

    for status, wav_path, err_msg in results:
        if status == "skipped":
            skipped += 1
        elif status == "error":
            print(f"\n  [ERROR] {wav_path}: {err_msg}")
            errors += 1
        else:
            success += 1

    total = len(wav_files)
    print(f"\n  Done — {success}/{total} saved "
          f"| {skipped} skipped (no transcript) | {errors} errors")


# ──────────────────────────────────────────────────────────────────────────────
# QUICK SANITY CHECK
# ──────────────────────────────────────────────────────────────────────────────

def verify_output(output_dir: str, n_samples: int = 3):
    """Load a few saved files and print their shapes to confirm correctness."""
    files = [f for f in os.listdir(output_dir) if f.endswith(".npz")]
    print(f"\nVerification — checking {min(n_samples, len(files))} saved files:")
    for fname in files[:n_samples]:
        data = np.load(os.path.join(output_dir, fname), allow_pickle=True)
        electrodogram = data["electrodogram"]
        log_mel       = data["log_mel"]
        transcript    = str(data["transcript"])
        band_edges    = data["band_edges_hz"]
        print(f"  {fname}")
        print(f"    electrodogram (vocoded mel) shape : {electrodogram.shape}  "
              f"(expected: 80 x T)")
        if "raw_electrodogram" in data:
            print(f"    raw electrodogram shape           : {data['raw_electrodogram'].shape}  "
                  f"(expected: {CONFIG['n_channels']} x T)")
        print(f"    log_mel shape                     : {log_mel.shape}  "
              f"(expected: {CONFIG['n_channels']} x T)")
        print(f"    freq range (ch1/ch16): "
              f"{band_edges[0, 0]:.1f}–{band_edges[0, 1]:.1f} Hz  /  "
              f"{band_edges[-1, 0]:.1f}–{band_edges[-1, 1]:.1f} Hz")
        print(f"    transcript                        : {transcript[:60]}...")


# ──────────────────────────────────────────────────────────────────────────────
# PATHS  — edit these lines to match your local setup
# ──────────────────────────────────────────────────────────────────────────────

TIMIT_ROOT = "TIMIT"               # relative to folder where script lives
OUTPUT_DIR = "processed-p2\\timit" # output folder (created automatically)
SPLITS     = ["TEST"]     # splits to process
VISUALISE  = True                  # set False to skip the diagnostic plot


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main():
    timit_root = TIMIT_ROOT
    output_dir = OUTPUT_DIR

    print("=" * 60)
    print("  Pipeline 2 - CI Baseline Encoding (Electrodogram)")
    print("=" * 60)
    print(f"  TIMIT root  : {timit_root}")
    print(f"  Output dir  : {output_dir}")
    print(f"  Config      : sr={CONFIG['sr']} | channels={CONFIG['n_channels']} | "
          f"gamma={CONFIG['gamma']} | LP_cutoff={CONFIG['env_lp_cutoff']} Hz")
    print()

    # Optional diagnostic visualisation on one sample
    if VISUALISE:
        print("Looking for a sample WAV for visualisation...")
        sample_wav = None
        for root, _, files in os.walk(timit_root):
            for f in files:
                if f.upper().endswith(".WAV"):
                    sample_wav = os.path.join(root, f)
                    break
            if sample_wav:
                break

        if sample_wav:
            print(f"  Sample: {sample_wav}")
            vis_dir = os.path.join(output_dir, "visualisations")
            os.makedirs(vis_dir, exist_ok=True)
            visualise_sample(sample_wav, CONFIG, save_dir=vis_dir)
        else:
            print("  [WARNING] No WAV file found - skipping visualisation.")

    # Process each requested split
    for split in SPLITS:
        split_root = os.path.join(timit_root, split)
        split_out  = os.path.join(output_dir, split.lower())

        if not os.path.isdir(split_root):
            print(f"[WARNING] Split directory not found, skipping: {split_root}")
            continue

        print(f"\nProcessing split: {split}")
        process_split(split_root, split_out, CONFIG)

    # Sanity check on TRAIN output
    train_out = os.path.join(output_dir, "train")
    if os.path.isdir(train_out):
        verify_output(train_out)

    print("\nPipeline 2 complete.")


if __name__ == "__main__":
    main()