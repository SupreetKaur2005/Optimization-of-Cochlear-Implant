# -*- coding: utf-8 -*-
"""
test_p2_pytorch_vocoder.py
==================================================
Demonstrates that the PyTorch-ported P2 baseline vocoder matches the
original Numpy vocoder output and produces nearly identical listener CER.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torchaudio.functional as TAF
from scipy.signal import butter, sosfiltfilt
import soundfile as sf
import librosa
from pathlib import Path
from tqdm import tqdm

# Make sure src is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.p2_processing import build_mel_filterbank, apply_pre_emphasis, extract_envelope, compress_dynamic_range, resynthesize_noise_vocoder
from src.p4_processing import char_vocab, normalize_text, ids_to_text, greedy_decode_batch, DifferentiableLogMel, CNNBiLSTMCTC, compute_cer_str, compute_wer

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Disabling cuDNN for eval-mode RNN backward stability if needed
torch.backends.cudnn.enabled = False

def sosfilt_pytorch(x, sos):
    if not isinstance(sos, torch.Tensor):
        sos = torch.tensor(sos, dtype=x.dtype, device=x.device)
    for i in range(sos.shape[0]):
        b = sos[i, :3]
        a = sos[i, 3:]
        x = TAF.lfilter(x, a, b)
    return x

def sosfiltfilt_pytorch(x, sos):
    # Forward pass
    y = sosfilt_pytorch(x, sos)
    # Reverse
    y_rev = torch.flip(y, dims=[-1])
    # Backward pass
    y_rev = sosfilt_pytorch(y_rev, sos)
    # Reverse back
    y_final = torch.flip(y_rev, dims=[-1])
    return y_final

# ── Ported PyTorch Vocoder ──────────────────────────────────────────────────
def resynthesize_noise_vocoder_pytorch(y, cfg, sos_list_np, sos_lp_np):
    # y: (B, L)
    B, L = y.shape
    dtype = y.dtype
    device = y.device
    
    # 1. Pre-emphasis
    y_pe = torch.zeros_like(y)
    y_pe[:, 0] = y[:, 0]
    y_pe[:, 1:] = y[:, 1:] - cfg["pre_emph_alpha"] * y[:, :-1]
    
    # 2. Deterministic white noise carrier generation
    rng = np.random.default_rng(42)
    noise_np = rng.normal(0.0, 1.0, size=(1, L)).astype(np.float32)
    noise = torch.tensor(noise_np, dtype=dtype, device=device).expand(B, L)
    
    resynthesized = torch.zeros_like(y_pe)
    sos_lp = torch.tensor(sos_lp_np, dtype=dtype, device=device)
    
    for k, sos_bp_np in enumerate(sos_list_np):
        sos_bp = torch.tensor(sos_bp_np, dtype=dtype, device=device)
        
        # Bandpass filter original speech
        ch_signal = sosfiltfilt_pytorch(y_pe, sos_bp)
        
        # Extract envelope
        rectified = torch.abs(ch_signal)
        env = sosfiltfilt_pytorch(rectified, sos_lp)
        env = torch.clamp(env, min=0.0)
        
        # Compress dynamic range
        env_max = env.max(dim=-1, keepdim=True).values
        # Match compression
        compressed = torch.where(env_max > 1e-10, env / (env_max + 1e-10), env)
        compressed = torch.pow(compressed, cfg["gamma"])
        
        # Filter noise carrier to matching band
        noise_ch = sosfiltfilt_pytorch(noise, sos_bp)
        
        # Modulate and accumulate
        resynthesized += noise_ch * compressed
        
    # Normalize RMS to match original audio level
    rms_orig = torch.sqrt(torch.mean(y ** 2, dim=-1, keepdim=True) + 1e-10)
    rms_resyn = torch.sqrt(torch.mean(resynthesized ** 2, dim=-1, keepdim=True) + 1e-10)
    resynthesized = resynthesized * (rms_orig / rms_resyn)
    
    return resynthesized

def main():
    # Load frozen listener
    checkpoint_path = "checkpoints/asr_ctc_best.pt"
    if not os.path.exists(checkpoint_path):
        sys.exit(f"[ERROR] Listener checkpoint not found at {checkpoint_path}")
        
    print(f"Loading objective listener: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}
        
    vocab_size = state["fc.weight"].shape[0] - 1
    listener = CNNBiLSTMCTC(n_mels=80, vocab_size=vocab_size, in_channels=2).to(device)
    listener.load_state_dict(state)
    listener.eval()
    for p in listener.parameters():
        p.requires_grad = False
        
    # Set up config (P2 Configuration)
    cfg = {
        "sr":               16000,
        "win_length":       400,
        "hop_length":       160,
        "pre_emph_alpha":   0.95,
        "n_channels":       16,
        "fmin":             100,
        "fmax":             8000,
        "filter_order":     4,
        "env_lp_cutoff":    400,
        "env_lp_order":     4,
        "gamma":            0.4,
    }
    
    # Pre-build Butterworth filterbank and LPF coefficients
    sos_list_np, _ = build_mel_filterbank(
        cfg["n_channels"], cfg["fmin"], cfg["fmax"], cfg["sr"], cfg["filter_order"]
    )
    sos_lp_np = butter(cfg["env_lp_order"], cfg["env_lp_cutoff"] / (cfg["sr"]/2.0), btype="low", output="sos")
    
    # Mel extractor for log-mel spectrogram matching
    log_mel_extractor = DifferentiableLogMel(sr=16000, n_mels=80).to(device)
    
    # ── Test file paths ───────────────────────────────────────────────────────
    test_dir = Path("TIMIT/TEST")
    test_paths = sorted(list(test_dir.rglob("*.WAV")) + list(test_dir.rglob("*.wav")))
    # Limit matching to prevent duplicates on Windows
    test_paths = sorted(list(set(test_dir.rglob("*.WAV")) | set(test_dir.rglob("*.wav"))))
    
    # Run comparison on a subset of 30 test utterances
    subset_paths = test_paths[:30]
    print(f"Comparing on {len(subset_paths)} test files...")
    
    chars = char_vocab()
    char2id = {c: i + 1 for i, c in enumerate(chars)}
    
    waveform_maes = []
    waveform_corrs = []
    
    cer_errors_np = 0
    cer_chars_np = 0
    cer_errors_pt = 0
    cer_chars_pt = 0
    
    for p in tqdm(subset_paths, desc="Processing files"):
        # 1. Load raw audio
        y_np, sr = sf.read(str(p))
        if y_np.ndim > 1:
            y_np = y_np.mean(axis=1)
        if sr != 16000:
            y_np = librosa.resample(y_np, orig_sr=sr, target_sr=16000)
            
        y_pt = torch.tensor(y_np, dtype=torch.float32, device=device).unsqueeze(0) # (1, L)
        
        # 2. Scipy/Numpy baseline vocoding
        y_voc_np = resynthesize_noise_vocoder(y_np, cfg, sos_list_np)
        
        # 3. PyTorch-ported vocoding
        with torch.no_grad():
            y_voc_pt_tensor = resynthesize_noise_vocoder_pytorch(y_pt, cfg, sos_list_np, sos_lp_np)
            y_voc_pt = y_voc_pt_tensor.squeeze(0).cpu().numpy()
            
        # 4. Compare waveforms
        mae = np.mean(np.abs(y_voc_np - y_voc_pt))
        corr = np.corrcoef(y_voc_np, y_voc_pt)[0, 1]
        waveform_maes.append(mae)
        waveform_corrs.append(corr)
        
        # 5. Extract features & decode using frozen listener
        raw_txt = load_transcript(str(p))
        sentence = normalize_text(raw_txt)
        
        # Numpy prediction path
        y_voc_np_tensor = torch.tensor(y_voc_np, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            log_mel_orig = log_mel_extractor(y_pt)
            log_mel_voc_np = log_mel_extractor(y_voc_np_tensor)
            
            t_len_np = min(log_mel_orig.shape[-1], log_mel_voc_np.shape[-1])
            feat_orig = log_mel_orig[:, :, :t_len_np].transpose(1, 2)
            feat_voc_np = log_mel_voc_np[:, :, :t_len_np].transpose(1, 2)
            features_np = torch.stack([feat_orig, feat_voc_np], dim=2)
            
            logits_np = listener(features_np)
            decoded_np = greedy_decode_batch(logits_np, blank_id=0)[0]
            pred_text_np = ids_to_text(decoded_np, chars)
            
        # PyTorch prediction path
        with torch.no_grad():
            log_mel_voc_pt = log_mel_extractor(y_voc_pt_tensor)
            
            t_len_pt = min(log_mel_orig.shape[-1], log_mel_voc_pt.shape[-1])
            feat_orig = log_mel_orig[:, :, :t_len_pt].transpose(1, 2)
            feat_voc_pt = log_mel_voc_pt[:, :, :t_len_pt].transpose(1, 2)
            features_pt = torch.stack([feat_orig, feat_voc_pt], dim=2)
            
            logits_pt = listener(features_pt)
            decoded_pt = greedy_decode_batch(logits_pt, blank_id=0)[0]
            pred_text_pt = ids_to_text(decoded_pt, chars)
            
        # Accumulate error rates
        cer_e_np, cer_n_np = compute_cer_str(pred_text_np, sentence)
        cer_errors_np += cer_e_np
        cer_chars_np += cer_n_np
        
        cer_e_pt, cer_n_pt = compute_cer_str(pred_text_pt, sentence)
        cer_errors_pt += cer_e_pt
        cer_chars_pt += cer_n_pt
        
    avg_mae = np.mean(waveform_maes)
    avg_corr = np.mean(waveform_corrs)
    
    cer_np = (cer_errors_np / cer_chars_np) * 100
    cer_pt = (cer_errors_pt / cer_chars_pt) * 100
    
    print("\n" + "=" * 60)
    print("  PORTABILITY VALIDATION RESULTS")
    print("=" * 60)
    print(f"  Avg Waveform MAE (Numpy vs PyTorch) : {avg_mae:.6f}")
    print(f"  Avg Waveform Pearson Correlation    : {avg_corr:.6f}  (Expected: ~1.00)")
    print("-" * 60)
    print(f"  Listener CER on Numpy Vocoder        : {cer_np:.2f}%")
    print(f"  Listener CER on PyTorch Vocoder      : {cer_pt:.2f}%")
    print(f"  Intelligibility Delta (CER)          : {np.abs(cer_np - cer_pt):.2f}%")
    print("=" * 60)
    
    # Assert similarity is high
    assert avg_corr > 0.99, "Waveforms are not highly correlated!"
    assert np.abs(cer_np - cer_pt) < 1.0, "CER difference is too large!"
    print("Validation check passed successfully!")

# Helper functions to load transcripts and normalize text from p4_processing
def load_transcript(wav_path: str) -> str:
    base = os.path.splitext(wav_path)[0]
    for ext in (".TXT", ".txt"):
        candidate = base + ext
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                content = f.read().strip()
                tokens = content.split()
                if len(tokens) > 2:
                    return " ".join(tokens[2:])
                return content
    return ""

if __name__ == "__main__":
    main()
