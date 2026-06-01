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
    resynthesize_noise_vocoder,
)

# ══════════════════════════════════════════════════════════════════════════
#  BEST PARAMETERS  (from bayesian_optimize.py — Trial 81, score = 0.4228)
# ══════════════════════════════════════════════════════════════════════════
BEST_CONFIG = dict(CONFIG)          # inherit all defaults first
BEST_CONFIG.update({
    "gamma":          0.7224,           # ASR-optimized compression exponent (was 0.40)
    "n_channels":     16,               # ASR-optimized number of CI channels (was 16)
    "fmin":           82.79,            # ASR-optimized lowest frequency Hz (was 100)
    "env_lp_cutoff":  723.05,           # ASR-optimized envelope low-pass cutoff (was 400)
})

# ── Paths ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent   # project root

TIMIT_ROOT = BASE_DIR / "TIMIT"
OUTPUT_DIR = BASE_DIR / "processed-p3" / "timit"
SPLITS     = ["TRAIN", "TEST"]                       # Process TRAIN and TEST splits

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
    print(f"  TIMIT root : {TIMIT_ROOT}")
    print(f"  Output dir : {OUTPUT_DIR}")
    print("=" * 60)

    # ── Build filterbank ONCE — reuse for every file ───────────────────
    sos_list, band_edges = build_mel_filterbank(
        n_channels  = cfg["n_channels"],
        fmin        = cfg["fmin"],
        fmax        = cfg["fmax"],
        sr          = cfg["sr"],
        order       = cfg["filter_order"],
    )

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
    spec_cfg_p1 = {
        "sr":         cfg["sr"],
        "n_fft":      512,
        "win_length": cfg["win_length"],
        "hop_length": cfg["hop_length"],
        "n_mels":     80,
        "fmin":       0,
        "fmax":       8000,
    }

    for split in SPLITS:
        split_wav_dir = TIMIT_ROOT / split
        split_out_dir = OUTPUT_DIR / split.lower()
        split_out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing split: {split}")
        wav_files = sorted(list(set(split_wav_dir.rglob("*.WAV")) | set(split_wav_dir.rglob("*.wav"))))
        if len(wav_files) == 0:
            print(f"  [WARNING] No WAV files found in {split_wav_dir}")
            continue

        print(f"  Found {len(wav_files)} WAV files to process ...")

        errors = []
        for wav_path in tqdm(wav_files, desc=f"Processing {split}", unit="file"):
            try:
                y, sr = sf.read(str(wav_path))

                # Mono conversion
                if y.ndim > 1:
                    y = y.mean(axis=1)

                # Resample if needed
                if sr != cfg["sr"]:
                    import librosa
                    y = librosa.resample(y, orig_sr=sr, target_sr=cfg["sr"])

                # 1. CI encode: generate optimised electrodogram
                raw_elec = generate_electrodogram_p3(y, cfg, sos_list)   # (C, T)
                # 2. Resynthesize to waveform using noise vocoder
                y_voc = resynthesize_noise_vocoder(y, cfg, sos_list)
                # 3. Extract 80-channel log-Mel from vocoded waveform
                electrodogram = extract_log_mel_from_y(y_voc, spec_cfg_p1)
                # Original 14-channel log_mel
                log_mel = extract_log_mel_from_y(y, spec_cfg)

                # Find transcript
                transcript = find_transcript(str(wav_path))
                if transcript is None:
                    transcript = ""

                # Build output filename  e.g. DR1_FCJF0_SA1.npy
                rel   = wav_path.relative_to(split_wav_dir)
                parts = list(rel.parts)           # ['DR1', 'FCJF0', 'SA1.WAV']
                stem  = "_".join(parts[:-1] + [Path(parts[-1]).stem])
                out_path_npy = split_out_dir / f"{stem}.npy"
                out_path_npz = split_out_dir / f"{stem}.npz"

                # Save legacy .npy and new .npz containing both representations
                np.save(str(out_path_npy), raw_elec)
                np.savez_compressed(
                    str(out_path_npz),
                    electrodogram=electrodogram,          # (80, T) - 80-mel of vocoded speech
                    raw_electrodogram=raw_elec,           # (C, T) - raw 14-ch electrodogram
                    log_mel=log_mel,                      # (C, T)
                    transcript=np.array(transcript),
                    band_edges_hz=band_edges
                )

            except Exception as exc:
                errors.append((wav_path, str(exc)))

        # Summary
        n_ok  = len(wav_files) - len(errors)
        print(f"\n  [OK] Saved {n_ok} electrodograms to {split_out_dir}")

        if errors:
            print(f"\n  [FAIL] {len(errors)} files failed:")
            for p, e in errors[:5]:
                print(f"      {p.name}: {e}")

    print("\n[DONE]  Next step: run compare_pipelines.py to generate report plots.")


if __name__ == "__main__":
    main()
