"""
sensitivity_analysis.py
=======================
Place this file inside your  src/  folder.

Run from project root:
    cd src
    python sensitivity_analysis.py

What it does:
  - Loads processed Pipeline-1 (Normal Hearing) features as reference
  - Varies each CI parameter one-at-a-time over its clinical range
  - Scores each config by comparing its output to the NH reference
  - Ranks parameters by how much they affect the output
  - Saves a ranking plot to  results/p3/sensitivity_ranking.png
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, sosfiltfilt
import librosa
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0.  PATHS  –  adjust if your layout differs
# ─────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent.parent   # project root
PROCESSED_P1  = ROOT / "processed-p1" / "timit" / "train"  # .npz files from Pipeline 1
TIMIT_ROOT    = ROOT / "TIMIT" / "TEST"                  # raw WAV files for validation
RESULTS_DIR   = ROOT / "results" / "p3"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# 1.  DEFAULT CI CONFIG  (same as p2_processing)
# ─────────────────────────────────────────────
CONFIG = {
    "sr":             16_000,
    "win_length":     400,
    "hop_length":     160,
    "pre_emph_alpha": 0.95,
    "n_channels":     16,
    "fmin":           100.0,
    "fmax":           8_000.0,
    "filter_order":   4,
    "env_lp_cutoff":  400.0,
    "env_lp_order":   4,
    "gamma":          0.4,
}

# ─────────────────────────────────────────────
# 2.  HELPER FUNCTIONS  (CI pipeline stages)
# ─────────────────────────────────────────────

def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)

def apply_pre_emphasis(y, alpha=0.95):
    return np.append(y[0], y[1:] - alpha * y[:-1])

def build_mel_filterbank(n_channels, fmin, fmax, sr, order):
    nyq        = sr / 2.0
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_channels + 2)
    hz_points  = mel_to_hz(mel_points)
    sos_list   = []
    for k in range(n_channels):
        lo = max(hz_points[k],     20.0)
        hi = min(hz_points[k + 2], nyq - 10.0)
        if lo >= hi:
            hi = lo + 50.0
        try:
            sos = butter(order, [lo / nyq, hi / nyq],
                         btype="bandpass", output="sos")
        except Exception:
            sos = butter(2, [lo / nyq, hi / nyq],
                         btype="bandpass", output="sos")
        sos_list.append(sos)
    return sos_list

def extract_envelope(channel_signal, sr, lp_cutoff, lp_order):
    rectified = np.abs(channel_signal)
    nyq       = sr / 2.0
    cutoff    = min(lp_cutoff, nyq - 10.0)
    sos       = butter(lp_order, cutoff / nyq, btype="low", output="sos")
    envelope  = sosfiltfilt(sos, rectified)
    return np.clip(envelope, 0, None)

def compress_dynamic_range(envelope, gamma=0.4):
    e     = np.clip(envelope, 0, None)
    e_max = e.max()
    if e_max > 1e-10:
        e = e / e_max
    return e ** gamma

def downsample_to_frames(envelope, hop_length):
    n_frames = 1 + (len(envelope) - hop_length) // hop_length
    frames   = np.array([
        np.sqrt(np.mean(envelope[i*hop_length: i*hop_length + hop_length] ** 2))
        for i in range(n_frames)
    ])
    return frames

def generate_electrodogram(y, cfg):
    """Run full CI pipeline → electrodogram (n_channels × T)."""
    sr         = cfg["sr"]
    n_channels = int(cfg["n_channels"])
    sos_list   = build_mel_filterbank(
        n_channels, cfg["fmin"], cfg["fmax"], sr, int(cfg["filter_order"])
    )
    y_pe           = apply_pre_emphasis(y, alpha=cfg["pre_emph_alpha"])
    channel_frames = []
    for k in range(n_channels):
        ch_sig     = sosfiltfilt(sos_list[k], y_pe)
        env        = extract_envelope(ch_sig, sr,
                                      cfg["env_lp_cutoff"],
                                      int(cfg["env_lp_order"]))
        compressed = compress_dynamic_range(env, gamma=cfg["gamma"])
        frames     = downsample_to_frames(compressed, cfg["hop_length"])
        channel_frames.append(frames)
    min_len      = min(f.shape[0] for f in channel_frames)
    channel_frames = [f[:min_len] for f in channel_frames]
    return np.stack(channel_frames, axis=0)          # (C, T)

# ─────────────────────────────────────────────
# 3.  OBJECTIVE / SCORE FUNCTION
# ─────────────────────────────────────────────

def objective_score(p1_feat, p2_feat):
    """
    Measures how similar CI output is to Normal-Hearing reference.
    Lower score = better (more NH-like).

    p1_feat : (80, T)  log-Mel from Pipeline 1
    p2_feat : (C,  T)  electrodogram from Pipeline 2/3
    """
    # Resize both to same time length
    T = min(p1_feat.shape[1], p2_feat.shape[1])
    p1 = p1_feat[:, :T].astype(np.float64)
    p2 = p2_feat[:, :T].astype(np.float64)

    # Normalise each to [0,1] for fair comparison
    def norm(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-8)

    p1n = norm(p1)
    p2n = norm(p2)

    # Use only the overlapping frequency dimension
    n_rows = min(p1n.shape[0], p2n.shape[0])
    p1n    = p1n[:n_rows, :]
    p2n    = p2n[:n_rows, :]

    # 1. Mean-squared error (spectral distortion)
    mse = np.mean((p1n - p2n) ** 2)

    # 2. Envelope correlation (temporal pattern similarity)
    env_p1   = p1n.mean(axis=0)
    env_p2   = p2n.mean(axis=0)
    corr_mat = np.corrcoef(env_p1, env_p2)
    corr     = corr_mat[0, 1] if not np.isnan(corr_mat[0, 1]) else 0.0

    # Combined: minimise MSE, maximise correlation
    score = mse - 0.3 * corr
    return float(score)

# ─────────────────────────────────────────────
# 4.  EVALUATE A FULL CONFIG ON VALIDATION FILES
# ─────────────────────────────────────────────

def evaluate_config(cfg, val_wav_files, p1_features_dict):
    """
    Run CI pipeline with cfg on every wav in val_wav_files.
    Compare to matching p1 feature.
    Returns mean score across all files.
    """
    scores = []
    for wav_path in val_wav_files:
        key = Path(wav_path).stem                  # filename without extension

        # Load p1 reference feature
        if key not in p1_features_dict:
            continue
        p1_feat = p1_features_dict[key]           # (80, T)

        # Load audio
        try:
            y, sr = librosa.load(wav_path, sr=cfg["sr"], mono=True)
        except Exception as e:
            print(f"  [SKIP] {wav_path}: {e}")
            continue
        if len(y) < cfg["hop_length"] * 4:
            continue

        # Run CI pipeline
        try:
            elec = generate_electrodogram(y, cfg)  # (C, T)
        except Exception as e:
            print(f"  [SKIP] CI error on {wav_path}: {e}")
            continue

        score = objective_score(p1_feat, elec)
        scores.append(score)

    return float(np.mean(scores)) if scores else 9999.0

# ─────────────────────────────────────────────
# 5.  DATA LOADING HELPERS
# ─────────────────────────────────────────────

def load_p1_features(processed_p1_dir, max_files=200):
    """
    Load pre-saved Pipeline-1 .npz features.
    Expected naming: <SPEAKER>_<SENTENCE>.npz  e.g. MXXX_SA1.npz
    """
    p1_dir   = Path(processed_p1_dir)
    npz_files = list(p1_dir.rglob("*.npz"))[:max_files]

    if not npz_files:
        raise FileNotFoundError(
            f"No .npz files found in {p1_dir}\n"
            f"Make sure you ran p1_processing.py first."
        )

    features = {}
    for f in npz_files:
        data = np.load(str(f))
        arr = data['log_mel']  # Extract log-mel spectrogram from .npz file
        # Support both (T,80) and (80,T) layouts
        if arr.ndim == 2 and arr.shape[1] == 80:
            arr = arr.T                           # → (80, T)
        features[f.stem] = arr

    print(f"  Loaded {len(features)} P1 feature files from {p1_dir}")
    return features

def load_val_wavs(timit_test_dir, max_files=200):
    """
    Collect WAV paths from TIMIT TEST directory.
    """
    test_dir  = Path(timit_test_dir)
    wav_files = list(test_dir.rglob("*.WAV")) + list(test_dir.rglob("*.wav"))
    wav_files = wav_files[:max_files]

    if not wav_files:
        raise FileNotFoundError(
            f"No WAV files found in {test_dir}\n"
            f"Check your TIMIT_ROOT path."
        )

    print(f"  Found {len(wav_files)} validation WAV files from {test_dir}")
    return [str(w) for w in wav_files]

# ─────────────────────────────────────────────
# 6.  SENSITIVITY ANALYSIS  (one-at-a-time)
# ─────────────────────────────────────────────

def sensitivity_analysis(val_files, p1_features_dict):
    """
    Vary each CI parameter one-at-a-time over its clinical range.
    All other parameters stay at CONFIG defaults.
    Ranks parameters by how much they change the objective score.
    """
    baseline_cfg = CONFIG.copy()

    # Baseline score with default config
    print("\n[1/2] Computing baseline score with default CONFIG ...")
    baseline_score = evaluate_config(baseline_cfg, val_files, p1_features_dict)
    print(f"      Baseline score: {baseline_score:.5f}\n")

    # Parameter search ranges
    param_ranges = {
        'gamma':          np.linspace(0.2, 0.8, 10),
        'env_lp_cutoff':  np.linspace(200, 600, 10),
        'n_channels':     np.arange(8, 23, 2),
        'pre_emph_alpha': np.linspace(0.85, 0.99, 10),
        'fmin':           np.linspace(100, 500, 10),
        'fmax':           np.linspace(4000, 8000, 10),
        'filter_order':   np.array([2, 3, 4, 5, 6]),
    }

    results = {}

    print("[2/2] Running one-at-a-time sensitivity ...\n")
    for param_name, values in param_ranges.items():
        print(f"  Testing parameter: {param_name}")
        scores = []
        for val in values:
            cfg              = baseline_cfg.copy()
            cfg[param_name]  = val
            s = evaluate_config(cfg, val_files, p1_features_dict)
            scores.append(s)
            print(f"    {param_name}={val:.3f}  →  score={s:.5f}")

        sensitivity = np.std(scores)
        best_val    = values[np.argmin(scores)]
        best_score  = min(scores)

        results[param_name] = {
            'values':      list(values),
            'scores':      scores,
            'sensitivity': sensitivity,
            'best_val':    best_val,
            'best_score':  best_score,
        }
        print(f"  ✓ {param_name:20s}  sensitivity={sensitivity:.5f}  "
              f"best_val={best_val:.3f}  best_score={best_score:.5f}\n")

    # ── Ranking ──────────────────────────────
    ranked = sorted(results.items(),
                    key=lambda x: x[1]['sensitivity'], reverse=True)

    print("\n" + "="*55)
    print("  PARAMETER IMPORTANCE RANKING")
    print("="*55)
    for rank, (name, data) in enumerate(ranked, 1):
        bar = "█" * int(data['sensitivity'] * 200)
        print(f"  {rank}. {name:20s}  {data['sensitivity']:.5f}  {bar}")
    print("="*55)

    print("\n  BEST VALUES FOUND (single-parameter sweep):")
    for name, data in ranked:
        print(f"  {name:20s}: default={CONFIG[name]:.3f}  "
              f"→  best={data['best_val']:.3f}  "
              f"(score {data['best_score']:.5f})")

    # ── Save plot ─────────────────────────────
    _plot_sensitivity(ranked, baseline_score)

    return results, ranked

# ─────────────────────────────────────────────
# 7.  PLOTTING
# ─────────────────────────────────────────────

def _plot_sensitivity(ranked, baseline_score):
    n      = len(ranked)
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    # --- Bar chart: sensitivity ranking ---
    ax = axes[0]
    names  = [r[0] for r in ranked]
    svals  = [r[1]['sensitivity'] for r in ranked]
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, n))
    bars   = ax.barh(names[::-1], svals[::-1], color=colors[::-1])
    ax.set_xlabel("Sensitivity (std of scores)", fontsize=12)
    ax.set_title("Parameter Sensitivity Ranking\n"
                 "(higher = more impact on CI quality)", fontsize=13)
    ax.axvline(0, color='gray', linewidth=0.8)
    for bar, val in zip(bars, svals[::-1]):
        ax.text(bar.get_width() + 0.0002, bar.get_y() + bar.get_height()/2,
                f'{val:.5f}', va='center', fontsize=9)
    ax.grid(axis='x', alpha=0.3)

    # --- Line plots: score vs param value ---
    ax2 = axes[1]
    for name, data in ranked[:4]:               # top-4 params only
        vals   = np.array(data['values'])
        scores = np.array(data['scores'])
        vals_n = (vals - vals.min()) / (vals.max() - vals.min() + 1e-8)
        ax2.plot(vals_n, scores, marker='o', label=name, linewidth=1.8)
    ax2.axhline(baseline_score, color='black', linestyle='--',
                linewidth=1.2, label=f'Baseline ({baseline_score:.4f})')
    ax2.set_xlabel("Normalised parameter value  [0=min, 1=max]", fontsize=11)
    ax2.set_ylabel("Objective score (lower = better)", fontsize=11)
    ax2.set_title("Score vs Parameter Value  (top-4 parameters)", fontsize=13)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / "sensitivity_ranking.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\n  Plot saved → {out}")

# ─────────────────────────────────────────────
# 8.  MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  CI PIPELINE — SENSITIVITY ANALYSIS")
    print("=" * 55)

    # ── Load data ─────────────────────────────
    print("\nLoading Pipeline-1 features ...")
    try:
        p1_features = load_p1_features(PROCESSED_P1, max_files=150)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

    print("\nLoading validation WAV files ...")
    try:
        val_wavs = load_val_wavs(TIMIT_ROOT, max_files=150)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

    # ── Build a reverse lookup: sentence_id → full_p1_key ────────────────
    # P1 keys look like  DR1_MJSW0_SI1010
    # WAV stems look like SI1010
    # We match on the LAST segment after the final underscore.
    sentence_to_p1key = {}
    for full_key in p1_features.keys():
        sentence_id = full_key.split("_")[-1]          # e.g. SI1010
        sentence_to_p1key[sentence_id] = full_key

    # Also try two-segment suffix (SPEAKER_SENTENCE) as fallback
    sentence2_to_p1key = {}
    for full_key in p1_features.keys():
        parts = full_key.split("_")
        if len(parts) >= 2:
            two_seg = "_".join(parts[-2:])             # e.g. MJSW0_SI1010
            sentence2_to_p1key[two_seg] = full_key

    matched_wavs = []
    for w in val_wavs:
        stem = Path(w).stem                            # e.g. SI1010
        if stem in sentence_to_p1key:
            matched_wavs.append(w)
        elif stem in sentence2_to_p1key:
            matched_wavs.append(w)

    print(f"\n  Matched {len(matched_wavs)} files present in both datasets.")

    # Patch p1_features so evaluate_config can look up by WAV stem directly
    for w in matched_wavs:
        stem = Path(w).stem
        if stem not in p1_features:
            if stem in sentence_to_p1key:
                p1_features[stem] = p1_features[sentence_to_p1key[stem]]
            elif stem in sentence2_to_p1key:
                p1_features[stem] = p1_features[sentence2_to_p1key[stem]]

    if len(matched_wavs) == 0:
        print("\n[ERROR] No matching files between P1 features and WAV files.")
        print("  P1 feature keys (first 5):", list(p1_features.keys())[:5])
        print("  WAV stems     (first 5):",
              [Path(w).stem for w in val_wavs[:5]])
        print("\n  Tip: Check how p1_processing.py names its output .npy files.")
        sys.exit(1)

    # ── Run analysis ─────────────────────────
    results, ranked = sensitivity_analysis(matched_wavs, p1_features)

    # ── Save raw results ──────────────────────
    out_npy = RESULTS_DIR / "sensitivity_results.npy"
    np.save(str(out_npy), results, allow_pickle=True)
    print(f"\n  Raw results saved → {out_npy}")

    print("\n[DONE]  Next step: run bayesian_optimize.py "
          "using the top-ranked parameters above.\n")