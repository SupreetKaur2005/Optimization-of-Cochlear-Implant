# -*- coding: utf-8 -*-
"""
Pipeline 1: Normal Hearing – Log-Mel Spectrogram Extraction
============================================================
Optimized for local execution with the TIMIT dataset.

Directory structure expected:
    TIMIT/
    ├── TRAIN/
    │   └── DR1/MXXX/SA1.WAV, SA1.TXT ...
    └── TEST/
        └── ...

Usage:
    python pipeline1_normal_hearing.py --timit_root /path/to/TIMIT --output_dir /path/to/output
"""

import os
import numpy as np
import librosa
import librosa.display          # explicit submodule import (fixes AttributeError)
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm           # pip install tqdm


# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  (matches the spec exactly)
# ──────────────────────────────────────────────────────────────────────────────
CONFIG = {
    "sr":           16_000,   # sampling rate
    "n_fft":        512,      # FFT size  ← fixed (was 400)
    "win_length":   400,      # 25 ms window @ 16 kHz
    "hop_length":   160,      # 10 ms hop   @ 16 kHz
    "n_mels":       80,       # Mel filters ← fixed (was 40)
    "fmin":         0,        # min frequency for Mel bank
    "fmax":         8_000,    # max frequency (Nyquist for 16 kHz)
}


# ──────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ──────────────────────────────────────────────────────────────────────────────

def extract_log_mel_from_y(y: np.ndarray, cfg: dict = CONFIG) -> np.ndarray:
    """Extract normalised log-Mel spectrogram from waveform array."""
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=cfg["sr"],
        n_fft=cfg["n_fft"],
        win_length=cfg["win_length"],
        hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"],
        fmin=cfg["fmin"],
        fmax=cfg["fmax"],
    )

    # Log compression (fixes dynamic range)
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)

    # Mean-variance normalisation
    log_mel_norm = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-8)

    return log_mel_norm


def extract_log_mel(wav_path: str, cfg: dict = CONFIG) -> np.ndarray:
    """
    Load a WAV file and return a normalised log-Mel spectrogram.

    Returns
    -------
    log_mel_norm : np.ndarray, shape (n_mels, T)
        Mean-variance normalised log-Mel spectrogram.
    """
    y, _ = librosa.load(wav_path, sr=cfg["sr"], mono=True)
    return extract_log_mel_from_y(y, cfg)


def extract_electrodogram_from_y(y: np.ndarray, cfg: dict = CONFIG) -> np.ndarray:
    """
    Generate electrodogram under P1 configuration (80 channels)
    using the CI encoding steps.
    """
    from p2_processing import generate_electrodogram, build_mel_filterbank
    ci_cfg = {
        "sr":             cfg["sr"],
        "win_length":     cfg["win_length"],
        "hop_length":     cfg["hop_length"],
        "pre_emph_alpha": 0.95,
        "n_channels":     cfg["n_mels"],  # 80 channels
        "fmin":           cfg["fmin"],    # 0 Hz
        "fmax":           cfg["fmax"],    # 8000 Hz
        "filter_order":   4,
        "env_lp_cutoff":  400,
        "env_lp_order":   4,
        "gamma":          0.4,
    }
    sos_list, band_edges = build_mel_filterbank(
        ci_cfg["n_channels"], ci_cfg["fmin"], ci_cfg["fmax"],
        ci_cfg["sr"], ci_cfg["filter_order"]
    )
    return generate_electrodogram(y, ci_cfg, sos_list=sos_list, band_edges=band_edges)



# ──────────────────────────────────────────────────────────────────────────────
# VISUALISATION  (runs on ONE sample to verify the pipeline visually)
# ──────────────────────────────────────────────────────────────────────────────

def visualise_sample(wav_path: str, cfg: dict = CONFIG, save_dir: str = None):
    """Generate and display (or save) diagnostic plots for one utterance."""

    y, sr = librosa.load(wav_path, sr=cfg["sr"], mono=True)

    fig, axes = plt.subplots(5, 1, figsize=(12, 18))
    fig.suptitle(f"Pipeline 1 – Normal Hearing\n{os.path.basename(wav_path)}", fontsize=13)

    # 1. Raw waveform
    axes[0].plot(np.linspace(0, len(y) / sr, len(y)), y, linewidth=0.5)
    axes[0].set_title("Raw Speech Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    # 2. STFT spectrogram
    stft = np.abs(librosa.stft(y, n_fft=cfg["n_fft"],
                               win_length=cfg["win_length"],
                               hop_length=cfg["hop_length"]))
    librosa.display.specshow(
        librosa.amplitude_to_db(stft, ref=np.max),
        sr=sr, hop_length=cfg["hop_length"],
        x_axis="time", y_axis="hz", ax=axes[1]
    )
    axes[1].set_title("STFT Spectrogram (Linear Frequency)")
    fig.colorbar(axes[1].collections[0], ax=axes[1], label="dB")

    # 3. Raw Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=cfg["n_fft"], win_length=cfg["win_length"],
        hop_length=cfg["hop_length"], n_mels=cfg["n_mels"],
        fmin=cfg["fmin"], fmax=cfg["fmax"]
    )
    librosa.display.specshow(
        librosa.power_to_db(mel_spec, ref=np.max),
        sr=sr, hop_length=cfg["hop_length"],
        x_axis="time", y_axis="mel", ax=axes[2]
    )
    axes[2].set_title(f"Log-Mel Spectrogram ({cfg['n_mels']} filters, n_fft={cfg['n_fft']})")
    fig.colorbar(axes[2].collections[0], ax=axes[2], label="dB")

    # 4. Normalised log-Mel (what gets saved)
    log_mel_norm = extract_log_mel(wav_path, cfg)
    librosa.display.specshow(
        log_mel_norm,
        sr=sr, hop_length=cfg["hop_length"],
        x_axis="time", y_axis="mel", ax=axes[3]
    )
    axes[3].set_title("Normalised Log-Mel (Pipeline Output — CNN Input)")
    fig.colorbar(axes[3].collections[0], ax=axes[3], label="Normalised dB")

    # 5. P1 Electrodogram (Option A — 80 channels)
    electrodogram = extract_electrodogram_from_y(y, cfg)
    t_frames = np.arange(electrodogram.shape[1]) * cfg["hop_length"] / sr
    im4 = axes[4].imshow(
        electrodogram,
        aspect="auto",
        origin="lower",
        extent=[t_frames[0], t_frames[-1], 0.5, cfg["n_mels"] + 0.5],
        cmap="inferno",
        vmin=0, vmax=1,
    )
    axes[4].set_title(f"P1 Electrodogram (Option A: C={cfg['n_mels']} electrodes) — Pipeline Output")
    axes[4].set_xlabel("Time (s)")
    axes[4].set_ylabel("Channel / Electrode")
    fig.colorbar(im4, ax=axes[4], label="Compressed Amplitude")

    plt.tight_layout()

    if save_dir:
        out_path = os.path.join(save_dir, "sample_visualisation.png")
        plt.savefig(out_path, dpi=150)
        print(f"  Saved visualisation -> {out_path}")
    else:
        plt.show()

    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# TRANSCRIPT LOADER  (case-insensitive — fixes silent failure on Linux)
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

def process_split(split_root: str, output_dir: str, cfg: dict = CONFIG):
    """
    Walk a TIMIT split directory (TRAIN or TEST), extract both log-Mel and
    electrodogram features for every utterance, and save compressed .npz files.

    Each .npz contains:
        log_mel        – np.ndarray (80, T), normalised log-Mel spectrogram
        electrodogram  – np.ndarray (80, T), P1 electrodogram
        transcript     – str, raw text transcript
    """
    os.makedirs(output_dir, exist_ok=True)

    # Collect all WAV files first so tqdm can show accurate progress
    wav_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(split_root)
        for f in files
        if f.upper().endswith(".WAV")   # case-insensitive match
    ]

    if not wav_files:
        print(f"  [WARNING] No WAV files found under: {split_root}")
        return

    skipped = 0
    errors  = 0

    for wav_path in tqdm(wav_files, desc=f"Processing {os.path.basename(split_root)}",
                         unit="utt", dynamic_ncols=True):

        transcript = find_transcript(wav_path)
        if transcript is None:
            skipped += 1
            continue

        try:
            y, _ = librosa.load(wav_path, sr=cfg["sr"], mono=True)
            log_mel = extract_log_mel_from_y(y, cfg)
            electrodogram = extract_electrodogram_from_y(y, cfg)
        except Exception as e:
            print(f"\n  [ERROR] {wav_path}: {e}")
            errors += 1
            continue

        # Build a unique ID from dialect / speaker / utterance
        parts   = Path(wav_path).parts
        utt_id  = Path(wav_path).stem.upper()
        speaker = parts[-2] if len(parts) >= 2 else "UNK"
        dialect = parts[-3] if len(parts) >= 3 else "UNK"
        uid     = f"{dialect}_{speaker}_{utt_id}"

        np.savez_compressed(
            os.path.join(output_dir, uid + ".npz"),
            log_mel=log_mel,
            electrodogram=electrodogram,
            transcript=np.array(transcript)   # stored as 0-d object array
        )

    total = len(wav_files)
    print(f"\n  Done — {total - skipped - errors}/{total} saved "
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
        log_mel = data["log_mel"]
        electrodogram = data["electrodogram"]
        transcript = str(data["transcript"])
        print(f"  {fname}")
        print(f"    log_mel shape       : {log_mel.shape}  (expected: 80 × T)")
        print(f"    electrodogram shape : {electrodogram.shape}  (expected: 80 × T)")
        print(f"    transcript          : {transcript[:60]}...")


# ──────────────────────────────────────────────────────────────────────────────
# PATHS  — edit these two lines if you move the dataset or want a different output
# ──────────────────────────────────────────────────────────────────────────────

TIMIT_ROOT = "TIMIT"               # relative to the folder where this script lives
OUTPUT_DIR = "processed-p1\\timit"    # output folder (will be created automatically)
SPLITS     = ["TRAIN", "TEST"]     # which splits to process
VISUALISE  = True                  # set False to skip the diagnostic plot


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main():
    timit_root = TIMIT_ROOT
    output_dir = OUTPUT_DIR

    print("=" * 60)
    print("  Pipeline 1 – Normal Hearing (Log-Mel Spectrogram)")
    print("=" * 60)
    print(f"  TIMIT root : {timit_root}")
    print(f"  Output dir : {output_dir}")
    print(f"  Config     : sr={CONFIG['sr']} | n_fft={CONFIG['n_fft']} | "
          f"n_mels={CONFIG['n_mels']} | hop={CONFIG['hop_length']}")
    print()

    # Optional visualisation on one sample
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
            print("  [WARNING] No WAV file found — skipping visualisation.")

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

    print("\nPipeline 1 complete.")


if __name__ == "__main__":
    main()