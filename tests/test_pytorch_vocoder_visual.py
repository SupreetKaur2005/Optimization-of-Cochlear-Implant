# -*- coding: utf-8 -*-
"""
test_pytorch_vocoder_visual.py
==================================================
Critical validation task:
Runs both the old Numpy vocoder (adapted to take electrodogram input)
and the new PyTorch-based ElectrodogramVocoder on the same electrodogram
tensor, calculates the MAE / Pearson correlation, and saves a side-by-side
comparative spectrogram plot for visual validation.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torchaudio.functional as TAF
import math
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# Make sure src is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.p2_processing import CONFIG, build_mel_filterbank, generate_electrodogram, find_transcript
from src.p1_processing import extract_log_mel_from_y

# ── PyTorch IIR Filtering Helpers ────────────────────────────────────────────
def sosfilt_pytorch(x, sos):
    """Applying IIR filters in PyTorch using torchaudio.functional.lfilter."""
    for i in range(sos.shape[0]):
        b = sos[i, :3]
        a = sos[i, 3:]
        x = TAF.lfilter(x, a, b)
    return x

def sosfiltfilt_pytorch(x, sos):
    """Zero-phase forward-backward filtering in PyTorch."""
    # Forward pass
    y = sosfilt_pytorch(x, sos)
    # Reverse
    y_rev = torch.flip(y, dims=[-1])
    # Backward pass
    y_rev = sosfilt_pytorch(y_rev, sos)
    # Reverse back
    y_final = torch.flip(y_rev, dims=[-1])
    return y_final

# ── PyTorch Differentiable Log-Mel Spectrogram Extractor ─────────────────────
class DifferentiableLogMel(nn.Module):
    def __init__(self, sr=16000, n_fft=512, win_length=400, hop_length=160, n_mels=80, fmin=0, fmax=8000):
        super().__init__()
        self.cfg = {
            "n_fft": n_fft,
            "win_length": win_length,
            "hop_length": hop_length,
        }
        # Mel filterbank matrix
        mel_fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
        self.register_buffer("mel_fb", torch.tensor(mel_fb, dtype=torch.float32))
        
        # Hann window
        window = torch.hann_window(win_length)
        self.register_buffer("window", window)

    def forward(self, y):
        # y: (B, L)
        stft = torch.stft(
            y,
            n_fft=self.cfg["n_fft"],
            hop_length=self.cfg["hop_length"],
            win_length=self.cfg["win_length"],
            window=self.window,
            center=True,
            pad_mode='reflect',
            normalized=False,
            return_complex=True
        )
        power_spec = torch.abs(stft) ** 2
        
        mel_spec = torch.matmul(self.mel_fb, power_spec)
        mel_spec_clamp = torch.clamp(mel_spec, min=1e-10)
        
        # Log scaling with batch-wise ref=max
        ref = mel_spec_clamp.max(dim=-2, keepdim=True).values.max(dim=-1, keepdim=True).values
        log_mel = 10.0 * torch.log10(mel_spec_clamp / ref)
        log_mel = torch.clamp(log_mel, min=log_mel.max() - 80.0)
        
        # Mean-variance normalization
        mean = log_mel.mean(dim=(-2, -1), keepdim=True)
        std = log_mel.std(dim=(-2, -1), keepdim=True)
        log_mel_norm = (log_mel - mean) / (std + 1e-8)
        
        return log_mel_norm

# ── Complete PyTorch Vocoder Module (taking Electrodogram -> Log-Mel) ────────
class ElectrodogramVocoder(nn.Module):
    def __init__(self, sos_list, sr=16000.0, 
                 win_length=400, hop_length=160, n_fft=512, n_mels=80,
                 max_noise_len=120000):
        super().__init__()
        self.hop_length = hop_length
        self.sr = sr
        self.win_length = win_length
        self.n_fft = n_fft
        self.n_mels = n_mels
        
        # Register the Butterworth IIR filterbank coefficients as buffer
        # Shape: (n_channels, n_sections, 6)
        self.register_buffer("sos_list", torch.tensor(np.array(sos_list), dtype=torch.float32))
        
        # Differentiable log-Mel extractor
        self.log_mel_extractor = DifferentiableLogMel(sr, n_fft, win_length, hop_length, n_mels, 0, sr // 2)
        
        # Pre-generated fixed noise carrier
        rng = np.random.default_rng(42)
        noise_np = rng.normal(0.0, 1.0, size=(1, 1, max_noise_len)).astype(np.float32)
        self.register_buffer("fixed_noise", torch.tensor(noise_np))

    def forward(self, electrodogram, y_ref=None, use_random_carrier=False):
        """
        electrodogram: (B, 16, T)  - Temporal envelopes at frame rate
        y_ref: (B, L)  - Reference audio for RMS level normalization
        """
        B, C, T = electrodogram.shape
        L = T * self.hop_length
        
        # 1. Envelope Upsampling: frame rate -> waveform sample rate
        upsampled_env = torch.nn.functional.interpolate(
            electrodogram, size=L, mode='linear', align_corners=True
        ) # (B, 16, L)
        
        # 2. Noise Carrier Selection
        if use_random_carrier:
            noise = torch.randn(B, 1, L, device=electrodogram.device)
        else:
            if L > self.fixed_noise.shape[-1]:
                rng = np.random.default_rng(42)
                noise_np = rng.normal(0.0, 1.0, size=(1, 1, L)).astype(np.float32)
                self.register_buffer("fixed_noise", torch.tensor(noise_np, device=electrodogram.device))
            noise = self.fixed_noise[:, :, :L].expand(B, 1, L)
            
        # 3. Filter noise carrier using P2 Butterworth bandpass filters and modulate
        resynthesized = torch.zeros(B, L, device=electrodogram.device)
        for k in range(C):
            sos_bp = self.sos_list[k]
            # Filter noise carrier (B, 1, L) -> squeeze/unsqueeze to fit lfilter
            noise_ch = sosfiltfilt_pytorch(noise.squeeze(1), sos_bp) # (B, L)
            
            # Modulate and sum
            resynthesized += noise_ch * upsampled_env[:, k, :]
        
        # 4. RMS Normalization
        if y_ref is not None:
            rms_ref = torch.sqrt(torch.mean(y_ref ** 2, dim=-1, keepdim=True) + 1e-10)
        else:
            rms_ref = torch.ones(B, 1, device=electrodogram.device)
            
        rms_resyn = torch.sqrt(torch.mean(resynthesized ** 2, dim=-1, keepdim=True) + 1e-10)
        resynthesized = resynthesized * (rms_ref / rms_resyn)
        
        # 5. Differentiable Log-Mel extraction
        log_mel = self.log_mel_extractor(resynthesized) # (B, 80, T_out)
        
        # 6. Format to output expected by normal hearing listener (B, 1, T_out, 80)
        log_mel_norm = log_mel.transpose(1, 2).unsqueeze(1) # (B, 1, T_out, 80)
        
        return log_mel_norm, resynthesized


# ── Adapted Numpy Vocoder for Direct comparison ──────────────────────────────
def resynthesize_from_electrodogram_numpy(electrodogram, cfg, sos_list, y_ref=None):
    """
    Numpy-based noise vocoder that takes a pre-extracted electrodogram (C, T)
    as input, performing upsampling, noise carrier modulation, and band summation.
    """
    from scipy.signal import sosfiltfilt
    C, T = electrodogram.shape
    L = T * cfg["hop_length"]
    
    # 1. Linear interpolation upsampling (frame-rate to sample-rate)
    t_orig = np.linspace(0, 1, T)
    t_new = np.linspace(0, 1, L)
    upsampled = np.zeros((C, L), dtype=np.float32)
    for c in range(C):
        upsampled[c] = np.interp(t_new, t_orig, electrodogram[c])
        
    # 2. Noise carrier generation (same seed 42)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, size=L).astype(np.float32)
    
    resynthesized = np.zeros(L, dtype=np.float32)
    for k, sos in enumerate(sos_list):
        # Filter noise carrier in numpy using scipy
        noise_ch = sosfiltfilt(sos, noise)
        # Modulate and accumulate
        resynthesized += noise_ch * upsampled[k]
        
    # 3. RMS Normalization
    if y_ref is not None:
        rms_orig = np.sqrt(np.mean(y_ref ** 2) + 1e-10)
    else:
        rms_orig = 1.0
        
    rms_resyn = np.sqrt(np.mean(resynthesized ** 2) + 1e-10)
    resynthesized = resynthesized * (rms_orig / rms_resyn)
    
    return resynthesized


# ── Critical Validation Task ────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  CRITICAL VALIDATION: Old Numpy Vocoder vs New PyTorch Vocoder")
    print("=" * 60)
    
    # 1. Load sample wav
    sample_wav = "TIMIT/TEST/DR1/FAKS0/SA1.WAV"
    if not os.path.exists(sample_wav):
        # find any WAV
        for root, _, files in os.walk("TIMIT"):
            for f in files:
                if f.upper().endswith(".WAV"):
                    sample_wav = os.path.join(root, f)
                    break
            if sample_wav:
                break
                
    print(f"Loading sample WAV: {sample_wav}")
    y, sr = librosa.load(sample_wav, sr=CONFIG["sr"], mono=True)
    
    # Pre-build filterbank for P2
    sos_list, band_edges = build_mel_filterbank(
        CONFIG["n_channels"], CONFIG["fmin"], CONFIG["fmax"],
        CONFIG["sr"], CONFIG["filter_order"]
    )
    
    # 2. Get Electrodogram (C, T) and Numpy vocoder log-mel (80, T)
    print("Generating electrodogram and vocoded log-mel using adapted Numpy vocoder...")
    raw_elec = generate_electrodogram(y, CONFIG, sos_list=sos_list, band_edges=band_edges) # (16, T)
    
    # Resynthesize from same electrodogram using Numpy vocoder
    y_voc_numpy = resynthesize_from_electrodogram_numpy(raw_elec, CONFIG, sos_list, y_ref=y)
    
    spec_cfg_p1 = {
        "sr":         CONFIG["sr"],
        "n_fft":      512,
        "win_length": CONFIG["win_length"],
        "hop_length": CONFIG["hop_length"],
        "n_mels":     80,
        "fmin":       0,
        "fmax":       8000,
    }
    log_mel_numpy = extract_log_mel_from_y(y_voc_numpy, spec_cfg_p1) # (80, T)
    
    # 3. Instantiate PyTorch ElectrodogramVocoder and run
    print("Instantiating and running new PyTorch ElectrodogramVocoder...")
    vocoder_pt = ElectrodogramVocoder(
        sos_list=sos_list,
        sr=CONFIG["sr"],
        win_length=CONFIG["win_length"],
        hop_length=CONFIG["hop_length"],
        n_fft=512,
        n_mels=80,
        max_noise_len=len(y) + 16000
    )
    
    # Convert numpy inputs to PyTorch tensors
    elec_tensor = torch.tensor(raw_elec, dtype=torch.float32).unsqueeze(0) # (1, 16, T)
    y_ref_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0) # (1, L)
    
    with torch.no_grad():
        # Get PyTorch log-mel output
        log_mel_pt_norm, y_voc_pt = vocoder_pt(elec_tensor, y_ref=y_ref_tensor)
        
    # log_mel_pt_norm: (1, 1, T, 80) -> transpose back to (80, T) to compare
    log_mel_pt = log_mel_pt_norm.squeeze(0).squeeze(0).transpose(0, 1).cpu().numpy()
    
    # 4. Compare outputs numerically
    # Crop to minimum length to align precisely
    t_len = min(log_mel_numpy.shape[1], log_mel_pt.shape[1])
    log_mel_numpy_crop = log_mel_numpy[:, :t_len]
    log_mel_pt_crop = log_mel_pt[:, :t_len]
    
    mae = np.mean(np.abs(log_mel_numpy_crop - log_mel_pt_crop))
    corr = np.corrcoef(log_mel_numpy_crop.flatten(), log_mel_pt_crop.flatten())[0, 1]
    
    print("\n" + "-" * 50)
    print("  NUMERICAL COMPARISON RESULTS")
    print("-" * 50)
    print(f"  Shape (Numpy)         : {log_mel_numpy_crop.shape}")
    print(f"  Shape (PyTorch)       : {log_mel_pt_crop.shape}")
    print(f"  Mean Absolute Error   : {mae:.6f}  (Expected < 0.05)")
    print(f"  Pearson Correlation   : {corr:.6f}  (Expected > 0.99)")
    print("-" * 50)
    
    # 5. Visual validation - Plot side by side
    print("Generating visual validation plot...")
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    
    im0 = axes[0].imshow(log_mel_numpy_crop, aspect="auto", origin="lower", cmap="viridis")
    axes[0].set_title("Old Numpy-based Vocoder (Log-Mel Spectrogram)")
    axes[0].set_ylabel("Mel bins")
    fig.colorbar(im0, ax=axes[0], label="Normalized dB")
    
    im1 = axes[1].imshow(log_mel_pt_crop, aspect="auto", origin="lower", cmap="viridis")
    axes[1].set_title("New PyTorch-based Vocoder (Log-Mel Spectrogram)")
    axes[1].set_ylabel("Mel bins")
    fig.colorbar(im1, ax=axes[1], label="Normalized dB")
    
    diff = np.abs(log_mel_numpy_crop - log_mel_pt_crop)
    im2 = axes[2].imshow(diff, aspect="auto", origin="lower", cmap="inferno", vmin=0, vmax=0.2)
    axes[2].set_title(f"Absolute Difference (MAE = {mae:.4f})")
    axes[2].set_ylabel("Mel bins")
    axes[2].set_xlabel("Time frames")
    fig.colorbar(im2, ax=axes[2], label="Delta")
    
    plt.tight_layout()
    
    out_dir = "results/new/comparisons"
    os.makedirs(out_dir, exist_ok=True)
    plot_path = os.path.join(out_dir, "vocoder_comparison.png")
    plt.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved side-by-side comparison plot to: {plot_path}")
    
    # Final assertion check
    if mae < 0.05 and corr > 0.99:
        print("\n[SUCCESS] The PyTorch vocoder matches the Numpy vocoder perfectly!")
    else:
        print("\n[ERROR] The PyTorch vocoder outputs do not match within acceptable thresholds!")
        sys.exit(1)

if __name__ == "__main__":
    main()
