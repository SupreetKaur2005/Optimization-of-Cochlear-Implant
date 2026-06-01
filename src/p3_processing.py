"""
p3_processing.py
================
Pipeline 3 — Optimized CI Encoder
Re-processes the full TIMIT TRAIN set using the best parameters
found by Bayesian optimization:

    gamma      = 0.4007   (was 0.40)
    n_channels = 14       (was 16)
    fmin       = 148.29   (was 100 Hz)

Outputs: .npy electrodograms in processed-p3/timit/train/
         Same format as processed-p2 → drop-in replacement.

Usage:
    cd src
    python p3_processing.py
"""

import os, sys
import numpy as np
import soundfile as sf
from pathlib import Path
from tqdm import tqdm

# ── Make sure src/ siblings are importable ────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from p2_processing import (
    CONFIG,
    build_mel_filterbank,
    apply_pre_emphasis,
    extract_envelope,
    compress_dynamic_range,
    downsample_to_frames,
    find_transcript,
)

# ══════════════════════════════════════════════════════════════════════════
#  BEST PARAMETERS  (from bayesian_optimize.py — Trial 81, score = 0.4228)
# ══════════════════════════════════════════════════════════════════════════
BEST_CONFIG = dict(CONFIG)          # inherit all defaults first
BEST_CONFIG.update({
    "gamma":      0.4007,           # compression exponent  (was 0.40)
    "n_channels": 14,               # number of CI channels (was 16)
    "fmin":       148.29,           # lowest frequency Hz   (was 100)
})

# ── Paths ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent   # project root

WAV_DIR  = BASE_DIR / "TIMIT" / "TRAIN"
OUT_DIR  = BASE_DIR / "processed-p3" / "timit" / "train"

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
#  CORE: generate one electrodogram with the optimised config
# ══════════════════════════════════════════════════════════════════════════
def generate_electrodogram_p3(
    y: np.ndarray,
    cfg: dict,
    sos_list: list,
) -> np.ndarray:
    """
    Full optimised CI encoding for one utterance.

    Parameters
    ----------
    y        : raw audio waveform (float32/64, 16 kHz)
    cfg      : parameter dict  (uses BEST_CONFIG)
    sos_list : pre-built filterbank  (call build_mel_filterbank once)

    Returns
    -------
    electrodogram : np.ndarray shape (n_channels, T)
        Each row = compressed temporal envelope of one CI channel.
    """
    sr         = cfg["sr"]
    hop_length = cfg["hop_length"]

    # Stage 1 — pre-emphasis  (shared across all channels)
    y_pe = apply_pre_emphasis(y, alpha=cfg["pre_emph_alpha"])

    channel_frames = []
    for k, sos in enumerate(sos_list):
        from scipy.signal import sosfiltfilt

        # Stage 2 — bandpass filter
        ch_signal = sosfiltfilt(sos, y_pe)

        # Stage 3 — envelope extraction
        env = extract_envelope(
            ch_signal, sr,
            lp_cutoff=cfg["env_lp_cutoff"],
            lp_order=cfg["env_lp_order"],
        )

        # Stage 4 — dynamic range compression
        compressed = compress_dynamic_range(env, gamma=cfg["gamma"])

        # Stage 5 — frame-rate downsampling
        frames = downsample_to_frames(compressed, hop_length)
        channel_frames.append(frames)

    # Stack → (C, T)
    return np.stack(channel_frames, axis=0).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    cfg = BEST_CONFIG

    print("=" * 60)
    print("  Pipeline 3 - Optimised CI Processing")
    print("=" * 60)
    print(f"  gamma      : {cfg['gamma']:.4f}  (default 0.40)")
    print(f"  n_channels : {cfg['n_channels']}       (default 16)")
    print(f"  fmin       : {cfg['fmin']:.2f} Hz  (default 100 Hz)")
    print(f"  fmax       : {cfg['fmax']} Hz")
    print(f"  Input WAVs : {WAV_DIR}")
    print(f"  Output dir : {OUT_DIR}")
    print("=" * 60)

    # ── Collect all WAV files (unique and sorted) ──────────────────────
    wav_files = sorted(list(set(WAV_DIR.rglob("*.WAV")) | set(WAV_DIR.rglob("*.wav"))))

    if len(wav_files) == 0:
        print(f"\n[ERROR] No WAV files found in {WAV_DIR}")
        print("        Check that TIMIT/TRAIN exists and contains .WAV files.")
        sys.exit(1)

    print(f"\n  Found {len(wav_files)} WAV files to process ...\n")

    # ── Build filterbank ONCE — reuse for every file ───────────────────
    sos_list, band_edges = build_mel_filterbank(
        n_channels  = cfg["n_channels"],
        fmin        = cfg["fmin"],
        fmax        = cfg["fmax"],
        sr          = cfg["sr"],
        order       = cfg["filter_order"],
    )

    # ── Process ───────────────────────────────────────────────────────
    errors = []
    from p1_processing import extract_log_mel_from_y
    spec_cfg = {
        "sr":         cfg["sr"],
        "n_fft":      512,
        "win_length": cfg["win_length"],
        "hop_length": cfg["hop_length"],
        "n_mels":     cfg["n_channels"],  # 14 channels
        "fmin":       cfg["fmin"],
        "fmax":       cfg["fmax"],
    }

    for wav_path in tqdm(wav_files, desc="Processing", unit="file"):
        try:
            y, sr = sf.read(str(wav_path))

            # Mono conversion
            if y.ndim > 1:
                y = y.mean(axis=1)

            # Resample if needed
            if sr != cfg["sr"]:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=cfg["sr"])

            # Generate optimised electrodogram
            elec = generate_electrodogram_p3(y, cfg, sos_list)   # (C, T)
            log_mel = extract_log_mel_from_y(y, spec_cfg)

            # Find transcript
            transcript = find_transcript(str(wav_path))
            if transcript is None:
                transcript = ""

            # Build output filename  e.g. DR1_FCJF0_SA1.npy
            # Mirror the directory structure of p2
            rel   = wav_path.relative_to(WAV_DIR)
            parts = list(rel.parts)           # ['DR1', 'FCJF0', 'SA1.WAV']
            stem  = "_".join(parts[:-1] + [Path(parts[-1]).stem])
            out_path_npy = OUT_DIR / f"{stem}.npy"
            out_path_npz = OUT_DIR / f"{stem}.npz"

            # Save legacy .npy and new .npz containing both representations
            np.save(str(out_path_npy), elec)
            np.savez_compressed(
                str(out_path_npz),
                electrodogram=elec,
                log_mel=log_mel,
                transcript=np.array(transcript),
                band_edges_hz=band_edges
            )

        except Exception as exc:
            errors.append((wav_path, str(exc)))

    # ── Summary ───────────────────────────────────────────────────────
    n_ok  = len(wav_files) - len(errors)
    print(f"\n  [OK] Saved {n_ok} electrodograms to {OUT_DIR}")

    if errors:
        print(f"\n  [FAIL] {len(errors)} files failed:")
        for p, e in errors[:5]:
            print(f"      {p.name}: {e}")

    print("\n[DONE]  Next step: run compare_pipelines.py to generate report plots.")


if __name__ == "__main__":
    main()
