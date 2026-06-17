# -*- coding: utf-8 -*-
"""
Pipeline 4: End-to-End Learnable Cochlear Implant (CI) Processing Strategy
========================================================================
Optimizes CI parameters (filters, compression exponents) end-to-end using 
a frozen pre-trained normal hearing listener and CTC loss.

UPDATED VERSION:
- Filterbank      : P4P SincNet trainable filterbank (with f_low, f_high per channel)
- Envelope        : Original torch.abs(x)
- Compression     : γ ∈ [0.2, 0.8], initialized at 0.4
- Carriers        : Fixed precomputed mel-band carriers (no trainable filterbank on noise)

Trainable parameters: 64 total
  - Filterbank: 32 (16 w_low + 16 w_high)
  - Envelope:   16 (cutoff frequencies)
  - Compression: 16 (gamma exponents)

FIXES APPLIED:
1. Correct STFT frame count formula (using actual PyTorch behavior)
2. Cached dynamic carrier generation
3. Fixed Hamming window formula (filter_len-1 denominator)
4. Added RMS normalization clamping to prevent gradient explosion
5. Added empty transcript safeguard
6. Restored original 2-channel listener input setup (clean + vocoded) for fair comparison
"""

import os
import sys
import math
import argparse
import random
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
import librosa
from scipy.signal import butter, sosfiltfilt as _sosfiltfilt
from functools import lru_cache

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
# Disable cuDNN to allow backward pass through frozen eval-mode RNNs (BiLSTM)
torch.backends.cudnn.enabled = False

# ── Vocabulary and Text Helpers ──────────────────────────────────────────────
def char_vocab():
    return list("abcdefghijklmnopqrstuvwxyz '")

ALLOWED_CHARS = set(char_vocab())

def normalize_text(text: str) -> str:
    lowered  = text.lower()
    filtered = "".join(c for c in lowered if c in ALLOWED_CHARS)
    return " ".join(filtered.replace("'", " ").split())

def ids_to_text(ids, chars):
    raw     = "".join(chars[i - 1] for i in ids if 1 <= i <= len(chars))
    cleaned = raw.replace("'", " ")
    return " ".join(cleaned.split())

def load_transcript(wav_path: str) -> str:
    base = os.path.splitext(wav_path)[0]
    for ext in (".TXT", ".txt"):
        candidate = base + ext
        if os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as f:
                content = f.read().strip()
                tokens = content.split()
                # TIMIT text format: "start_sample end_sample transcript..."
                if len(tokens) > 2:
                    return " ".join(tokens[2:])
                return content
    return ""

def levenshtein(a, b):
    m, n = len(a), len(b)
    if m == 0: return n
    if n == 0: return m
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if a[i-1] == b[j-1] else 1 + min(prev, dp[j], dp[j-1])
            prev = temp
    return dp[n]

def compute_wer(pred_text, ref_text):
    return levenshtein(pred_text.split(), ref_text.split()), max(len(ref_text.split()), 1)

def compute_cer_str(pred_text, ref_text):
    return levenshtein(list(pred_text), list(ref_text)), max(len(ref_text), 1)

# ── Helper: Correct STFT frame count computation ─────────────────────────────
def compute_stft_frames(audio_len, n_fft=512, win_length=400, hop_length=160, center=True):
    """
    Compute number of STFT frames for given audio length matching PyTorch's torch.stft.
    
    For center=True: pads with win_length//2 on both sides
    Formula: n_frames = 1 + (audio_len + 2*(win_length//2) - win_length) // hop_length
            = 1 + audio_len // hop_length
    """
    if center:
        # PyTorch with center=True: n_frames = 1 + audio_len // hop_length
        return 1 + audio_len // hop_length
    else:
        # Without center: n_frames = 1 + (audio_len - win_length) // hop_length
        return 1 + max(0, (audio_len - win_length)) // hop_length

# ── Dataset for Raw Waveforms ───────────────────────────────────────────────
class TIMITRawDataset(Dataset):
    def __init__(self, paths, chars):
        self.paths = paths
        self.char2id = {c: i + 1 for i, c in enumerate(chars)}
        
        # Pre-load/cache everything in memory since TIMIT is small
        print(f"  Caching {len(paths)} files in memory...")
        self.samples = []
        for p in tqdm(paths, desc="Loading WAVs", leave=False):
            y, sr = sf.read(str(p))
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != 16000:
                y = librosa.resample(y, orig_sr=sr, target_sr=16000)
            
            raw_txt = load_transcript(str(p))
            sentence = normalize_text(raw_txt)
            
            # Skip empty transcripts
            if not sentence:
                print(f"  Warning: Empty transcript for {p}, skipping")
                continue
                
            label = [self.char2id[c] for c in sentence if c in self.char2id]
            uid = Path(p).stem
            # build speaker/dialect uid: e.g. DR1_FCJF0_SA1
            parts = Path(p).parts
            speaker = parts[-2] if len(parts) >= 2 else "UNK"
            dialect = parts[-3] if len(parts) >= 3 else "UNK"
            uid = f"{dialect}_{speaker}_{uid}"
            
            self.samples.append({
                "y": torch.tensor(y, dtype=torch.float32),
                "label": torch.tensor(label, dtype=torch.long),
                "sentence": sentence,
                "uid": uid
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return s["y"], s["label"], s["sentence"], s["uid"]

def collate_raw_fn(batch):
    ys, labels, sentences, uids = zip(*batch)
    y_lens = torch.tensor([y.shape[0] for y in ys], dtype=torch.long)
    label_lens = torch.tensor([l.shape[0] for l in labels], dtype=torch.long)
    ys_pad = pad_sequence(ys, batch_first=True)
    labels_pad = pad_sequence(labels, batch_first=True)
    return ys_pad, labels_pad, y_lens, label_lens, list(sentences), list(uids)

# ── Differentiable Log-Mel Feature Extractor ──────────────────────────────
class DifferentiableLogMel(nn.Module):
    def __init__(self, sr=16000, n_fft=512, win_length=400, hop_length=160, n_mels=80, fmin=0, fmax=8000):
        super().__init__()
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.cfg = {
            "n_fft": n_fft,
            "win_length": win_length,
            "hop_length": hop_length,
        }
        # Mel filterbank tensor
        mel_fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
        self.register_buffer("mel_fb", torch.tensor(mel_fb, dtype=torch.float32))
        
        # Hann window (using correct Hamming for consistency, but Hann is fine)
        window = torch.hann_window(win_length)
        self.register_buffer("window", window)

    def get_num_frames(self, audio_len):
        """Compute number of output frames for a given audio length (samples)."""
        return compute_stft_frames(audio_len, self.n_fft, self.win_length, self.hop_length, center=True)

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

# ── P4 Differentiable CI Encoder and Vocoder Pipeline ────────────────────────
class ConstrainedSincFilterbank(nn.Module):
    """
    Learnable bandpass filterbank using the SincNet approach.
    """
    def __init__(self, n_channels=16, fmin=100.0, fmax=8000.0, sr=16000.0, filter_len=257):
        super().__init__()
        self.n_channels = n_channels
        self.sr         = sr
        self.filter_len = filter_len
        self.fmin       = fmin
        self.fmax       = fmax

        # Compute P2's exact mel-spaced frequency edges
        mel_lo  = 2595.0 * np.log10(1.0 + fmin  / 700.0)
        mel_hi  = 2595.0 * np.log10(1.0 + fmax  / 700.0)
        mel_pts = np.linspace(mel_lo, mel_hi, n_channels + 2)
        hz_pts  = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
        p2_f_low  = hz_pts[:-2].copy()
        p2_f_high = hz_pts[2: ].copy()

        def _logit(p):
            p = np.clip(p, 1e-6, 1.0 - 1e-6)
            return np.log(p / (1.0 - p))

        denom_low   = np.clip(fmax - 50.0 - fmin, 1.0, None)
        p_low       = (p2_f_low  - fmin) / denom_low
        w_low_init  = _logit(p_low).astype(np.float32)

        denom_high  = np.clip(fmax - p2_f_low - 50.0, 1.0, None)
        p_high      = (p2_f_high - p2_f_low - 50.0) / denom_high
        w_high_init = _logit(p_high).astype(np.float32)

        self.w_low  = nn.Parameter(torch.tensor(w_low_init))
        self.w_high = nn.Parameter(torch.tensor(w_high_init))

        # Fixed buffers: time axis and Hamming window (FIXED: use filter_len-1)
        half    = (filter_len - 1) // 2
        t       = torch.arange(-half, half + 1, dtype=torch.float32)
        # Correct Hamming window: 0.54 - 0.46 * cos(2π * n / (N-1))
        hamming = 0.54 - 0.46 * torch.cos(
            2.0 * math.pi * torch.arange(filter_len, dtype=torch.float32) / (filter_len - 1)
        )
        self.register_buffer("t",       t)
        self.register_buffer("hamming", hamming)

    def get_frequencies(self):
        """Return (f_low, f_high) tensors in Hz, shape (n_channels,) each."""
        f_low  = self.fmin + (self.fmax - 50.0 - self.fmin) * torch.sigmoid(self.w_low)
        f_high = f_low + 50.0 + (self.fmax - f_low - 50.0) * torch.sigmoid(self.w_high)
        return f_low, f_high

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(1)

        f_low, f_high = self.get_frequencies()

        fl = f_low.unsqueeze(1)  / self.sr
        fh = f_high.unsqueeze(1) / self.sr
        t  = self.t.unsqueeze(0)

        h = (2.0 * fh * torch.sinc(2.0 * fh * t)
           - 2.0 * fl * torch.sinc(2.0 * fl * t))

        kernels = (h * self.hamming.unsqueeze(0)).unsqueeze(1)

        return torch.nn.functional.conv1d(
            x, kernels, padding=self.filter_len // 2
        )

class LearnableCutoffEnvelope(nn.Module):
    """Original envelope extraction using torch.abs(x)"""
    def __init__(self, n_channels=16, sr=16000.0, filter_len=129, init_cutoff=400.0):
        super().__init__()
        self.n_channels = n_channels
        self.sr = sr
        self.filter_len = filter_len
        
        init_val = math.log((init_cutoff - 50.0) / (1000.0 - init_cutoff))
        self.w_cutoffs = nn.Parameter(torch.full((n_channels,), init_val, dtype=torch.float32))
        
        half_len = (filter_len - 1) // 2
        t = torch.arange(-half_len, half_len + 1, dtype=torch.float32)
        self.register_buffer("t", t)
        
        # Correct Hamming window: 0.54 - 0.46 * cos(2π * n / (N-1))
        window = 0.54 - 0.46 * torch.cos(
            2 * math.pi * torch.arange(filter_len, dtype=torch.float32) / (filter_len - 1)
        )
        self.register_buffer("window", window)

    def forward(self, x):
        rectified = torch.abs(x)
        cutoffs = 50.0 + (1000.0 - 50.0) * torch.sigmoid(self.w_cutoffs)
        fc_norm = cutoffs.unsqueeze(1) / self.sr
        
        g_lp = 2.0 * fc_norm * torch.sinc(2.0 * fc_norm * self.t.unsqueeze(0))
        kernels = (g_lp * self.window.unsqueeze(0)).unsqueeze(1)
        padding = self.filter_len // 2
        
        envelopes = torch.nn.functional.conv1d(rectified, kernels, padding=padding, groups=self.n_channels)
        return torch.clamp(envelopes, min=0.0)

class LearnableCompression(nn.Module):
    """Compression with gamma ∈ [0.2, 0.8], initialized at 0.4."""
    def __init__(self, n_channels=16):
        super().__init__()
        self.w_gammas = nn.Parameter(torch.full((n_channels,), -0.693, dtype=torch.float32))

    def forward(self, x):
        gammas = 0.2 + 0.6 * torch.sigmoid(self.w_gammas)
        x_max = x.max(dim=-1, keepdim=True).values
        x_norm = x / (x_max + 1e-10)
        gammas = gammas.view(1, -1, 1)
        return torch.pow(x_norm + 1e-10, gammas)

class P4Model(nn.Module):
    def __init__(self, n_channels=16, fmin=100.0, fmax=8000.0, sr=16000.0, 
                 envelope_filter_len=129, filterbank_filter_len=257, hop_length=160, max_noise_len=120000):
        super().__init__()
        self.n_channels = n_channels
        self.hop_length = hop_length
        self.sr = sr
        
        # Modules
        self.filterbank = ConstrainedSincFilterbank(n_channels, fmin, fmax, sr, filter_len=filterbank_filter_len)
        self.envelope = LearnableCutoffEnvelope(n_channels, sr, envelope_filter_len)
        self.compression = LearnableCompression(n_channels)

        # Cache for dynamic carriers (to avoid recreating every forward pass)
        self.carrier_cache = {}
        
        # Pre-compute fixed per-channel bandpass-filtered carriers
        mel_pts = np.linspace(
            2595.0 * np.log10(1.0 + fmin / 700.0),
            2595.0 * np.log10(1.0 + fmax / 700.0),
            n_channels + 2,
        )
        hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
        nyq = sr / 2.0
        rng = np.random.default_rng(42)
        raw_noise = rng.normal(0.0, 1.0, size=(max_noise_len,)).astype(np.float32)
        carriers_np = np.zeros((1, n_channels, max_noise_len), dtype=np.float32)
        for k in range(n_channels):
            lo = float(np.clip(hz_pts[k],     1.0, nyq - 1.0))
            hi = float(np.clip(hz_pts[k + 2], 2.0, nyq - 1.0))
            if lo >= hi:
                hi = lo + 50.0
            sos = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
            carriers_np[0, k, :] = _sosfiltfilt(sos, raw_noise)
        self.register_buffer("fixed_carriers", torch.tensor(carriers_np))

    def get_carriers(self, length, device):
        """Get carriers of required length, using cache if available."""
        if length in self.carrier_cache:
            return self.carrier_cache[length].to(device)
        
        # Generate new carriers
        mel_pts = np.linspace(
            2595.0 * np.log10(1.0 + 100.0 / 700.0),
            2595.0 * np.log10(1.0 + 8000.0 / 700.0),
            self.n_channels + 2,
        )
        hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
        nyq = self.sr / 2.0
        rng = np.random.default_rng(42)
        raw_noise = rng.normal(0.0, 1.0, size=(length,)).astype(np.float32)
        carriers_np = np.zeros((1, self.n_channels, length), dtype=np.float32)
        for k in range(self.n_channels):
            lo = float(np.clip(hz_pts[k],     1.0, nyq - 1.0))
            hi = float(np.clip(hz_pts[k + 2], 2.0, nyq - 1.0))
            if lo >= hi:
                hi = lo + 50.0
            sos = butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
            carriers_np[0, k, :] = _sosfiltfilt(sos, raw_noise)
        
        carriers = torch.tensor(carriers_np)
        self.carrier_cache[length] = carriers
        return carriers.to(device)

    def forward(self, y, y_lens):
        B, L = y.shape
        
        # 1. CI Encoder
        filtered = self.filterbank(y)
        env = self.envelope(filtered)
        comp = self.compression(env)
        
        # 2. Downsample continuous envelope to frame rate (RMS pooling)
        comp_squared = comp ** 2
        avg_squared = torch.nn.functional.avg_pool1d(comp_squared, kernel_size=self.hop_length, stride=self.hop_length)
        electrodogram = torch.sqrt(torch.clamp(avg_squared, min=1e-10))
        
        # 3. Upsample electrodogram back to L
        upsampled_env = torch.nn.functional.interpolate(electrodogram, size=L, mode='linear', align_corners=True)
        
        # 4. Modulate fixed per-channel carriers
        if L > self.fixed_carriers.shape[-1]:
            carriers = self.get_carriers(L, y.device).expand(B, self.n_channels, L)
        else:
            carriers = self.fixed_carriers[:, :, :L].to(y.device).expand(B, self.n_channels, L)

        modulated = upsampled_env * carriers
        resynthesized = modulated.sum(dim=1)
        
        # RMS Normalization with clamping to prevent explosion
        rms_orig = torch.sqrt(torch.mean(y ** 2, dim=-1, keepdim=True) + 1e-10)
        rms_resyn = torch.sqrt(torch.mean(resynthesized ** 2, dim=-1, keepdim=True) + 1e-10)
        scale = rms_orig / (rms_resyn + 1e-6)
        scale = torch.clamp(scale, max=20.0)  # Prevent extreme scaling
        resynthesized = resynthesized * scale
        
        return resynthesized, electrodogram

# ── Frozen Listener Architecture (2-channel input setup) ─────────────────────
class CNNBiLSTMCTC(nn.Module):
    def __init__(self, n_mels=80, vocab_size=29, cnn_channels=(32, 64, 128), lstm_hidden=384, lstm_layers=3, dropout=0.0, in_channels=2):
        super().__init__()
        cnn_blocks = []
        in_ch = in_channels
        for out_ch in cnn_channels:
            cnn_blocks += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout),
                nn.MaxPool2d(kernel_size=(1, 2)),
            ]
            in_ch = out_ch
        self.cnn      = nn.Sequential(*cnn_blocks)
        freq_out      = n_mels // (2 ** len(cnn_channels))
        self.flat_dim = cnn_channels[-1] * freq_out
        self.lstm = nn.LSTM(
            input_size=self.flat_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,
        )
        self.lstm_norm = nn.LayerNorm(lstm_hidden * 2)
        self.fc = nn.Linear(lstm_hidden * 2, vocab_size + 1)

    def forward(self, x):
        if x.ndim == 3:
            B, T, F = x.shape
            x = x.unsqueeze(1)                                        # (B, 1, T, 80)
        else:
            B, T, C, F = x.shape
            x = x.permute(0, 2, 1, 3)                                 # (B, C, T, 80)
        x = self.cnn(x)                                           # (B, C, T, F')
        B, C_out, T2, F2 = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(B, T2, C_out * F2)
        x, _ = self.lstm(x)
        x = self.lstm_norm(x)
        return self.fc(x)

# ── Decoding & Logging ──────────────────────────────────────────────────────
def greedy_decode_batch(logits_batch, lengths=None, blank_id=0):
    preds = torch.argmax(logits_batch, dim=-1).cpu().tolist()
    decoded = []
    for i, pred_seq in enumerate(preds):
        out, prev = [], None
        length = len(pred_seq) if lengths is None else lengths[i]
        for p in pred_seq[:length]:
            if p != prev and p != blank_id:
                out.append(p)
            prev = p
        decoded.append(out)
    return decoded

# ── Main Training and Evaluation Routine ────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="P4 Learnable CI Strategy (P4P Filterbank + Updated Compression)")
    parser.add_argument("--timit_root", type=str, default="TIMIT", help="Path to TIMIT directory")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/asr_ctc_best.pt", help="Path to objective listener checkpoint")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate for CI parameters")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "dry_run", "eval"], help="Execution mode")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # 1. Load frozen objective listener (expects single channel input)
    if not os.path.exists(args.checkpoint):
        sys.exit(f"[ERROR] Listener checkpoint not found at {args.checkpoint}")
        
    print(f"Loading objective listener: {args.checkpoint}")
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}
        
    vocab_size = state["fc.weight"].shape[0] - 1
    in_channels = state["cnn.0.weight"].shape[1] if "cnn.0.weight" in state else 2
    assert in_channels == 2, "Frozen listener must be a 2-channel input model."
    
    listener = CNNBiLSTMCTC(n_mels=80, vocab_size=vocab_size, in_channels=in_channels).to(device)
    listener.load_state_dict(state)
    listener.eval()
    for p in listener.parameters():
        p.requires_grad = False
        
    # 2. Gather files
    train_dir = Path(args.timit_root) / "TRAIN"
    test_dir = Path(args.timit_root) / "TEST"
    
    if not train_dir.exists() or not test_dir.exists():
        sys.exit(f"[ERROR] TIMIT directory invalid. Check {train_dir} and {test_dir}")
        
    train_paths = sorted(list(set(train_dir.rglob("*.WAV")) | set(train_dir.rglob("*.wav"))))
    test_paths = sorted(list(set(test_dir.rglob("*.WAV")) | set(test_dir.rglob("*.wav"))))
    
    if args.mode == "dry_run":
        print("[DRY RUN] Using small subsets of dataset")
        train_paths = train_paths[:32]
        test_paths = test_paths[:16]
        args.epochs = 2
    else:
        random.seed(SEED)
        random.shuffle(train_paths)
        train_paths = train_paths[:300]
        print(f"Subselected {len(train_paths)} training paths for optimization.")
        
    chars = char_vocab()
    
    print("Loading TRAIN dataset...")
    train_ds = TIMITRawDataset(train_paths, chars)
    print("Loading TEST dataset...")
    test_ds = TIMITRawDataset(test_paths, chars)
    
    g = torch.Generator()
    g.manual_seed(SEED)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_raw_fn, generator=g)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_raw_fn)
    
    # 3. Instantiate learnable P4 model
    p4_model = P4Model(n_channels=16, fmin=100.0, fmax=8000.0, sr=16000.0).to(device)
    log_mel_extractor = DifferentiableLogMel(sr=16000, n_mels=80).to(device)
    
    criterion = nn.CTCLoss(blank=0, zero_infinity=True).to(device)
    optimizer = torch.optim.Adam(p4_model.parameters(), lr=args.lr)
    
    print(f"\nTraining learnable CI strategy for {args.epochs} epochs...")
    total_params = sum(p.numel() for p in p4_model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params}")
    
    def print_params(epoch_str):
        with torch.no_grad():
            f_low, f_high = p4_model.filterbank.get_frequencies()
            cutoffs = 50.0 + (1000.0 - 50.0) * torch.sigmoid(p4_model.envelope.w_cutoffs)
            gammas = 0.2 + 0.6 * torch.sigmoid(p4_model.compression.w_gammas)
            print(f"[{epoch_str}] Filter f_low  (ch0/ch7/ch15): {f_low[0]:.1f}/{f_low[7]:.1f}/{f_low[15]:.1f} Hz")
            print(f"[{epoch_str}] Filter f_high (ch0/ch7/ch15): {f_high[0]:.1f}/{f_high[7]:.1f}/{f_high[15]:.1f} Hz")
            print(f"[{epoch_str}] Cutoffs       (ch0/ch7/ch15): {cutoffs[0]:.1f}/{cutoffs[7]:.1f}/{cutoffs[15]:.1f} Hz")
            print(f"[{epoch_str}] Gammas        (ch0/ch7/ch15): {gammas[0]:.3f}/{gammas[7]:.3f}/{gammas[15]:.3f}")

    print_params("INIT")
    
    if args.mode in ["train", "dry_run"]:
        for epoch in range(1, args.epochs + 1):
            p4_model.train()
            total_loss = 0.0
            n_batches = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch:2d}/{args.epochs}", leave=False)
            for ys, labels, y_lens, label_lens, sentences, uids in pbar:
                # Skip batch if any transcript is empty (safeguard)
                if (label_lens == 0).any():
                    print(f"  Warning: Skipping batch with empty transcript")
                    continue
                
                ys = ys.to(device)
                labels = labels.to(device)
                
                # Forward pass
                vocoded, electrodogram = p4_model(ys, y_lens)
                
                # Features extraction (extract 2 channels: log-mel of orig and log-mel of vocoded)
                log_mel_orig = log_mel_extractor(ys)      # (B, 80, T)
                log_mel_voc = log_mel_extractor(vocoded)  # (B, 80, T)
                
                # Check times align
                t_len = min(log_mel_orig.shape[-1], log_mel_voc.shape[-1])
                log_mel_orig = log_mel_orig[:, :, :t_len]
                log_mel_voc = log_mel_voc[:, :, :t_len]
                
                # Stack features -> (B, T, 2, 80)
                feat_orig = log_mel_orig.transpose(1, 2)
                feat_voc = log_mel_voc.transpose(1, 2)
                features = torch.stack([feat_orig, feat_voc], dim=2)  # (B, T, 2, 80)
                
                # Listen
                logits = listener(features)  # (B, T, vocab_size + 1)
                log_probs = torch.nn.functional.log_softmax(logits, dim=-1).permute(1, 0, 2)
                
                # CTC Loss
                labels_flat = [l[:l_len] for l, l_len in zip(labels, label_lens)]
                labels_flat = torch.cat(labels_flat)
                
                # Compute per-sample input lengths (frames) using correct formula
                t_len = log_mel_voc.shape[-1]
                input_lengths = []
                for y_len in y_lens:
                    n_frames = compute_stft_frames(y_len.item(), hop_length=160, win_length=400, center=True)
                    n_frames = max(1, min(n_frames, t_len))
                    input_lengths.append(n_frames)
                input_lengths = torch.tensor(input_lengths, dtype=torch.long, device=device)
                
                loss = criterion(log_probs, labels_flat, input_lengths, label_lens)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                n_batches += 1
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            
            pbar.close()
            avg_loss = total_loss / max(n_batches, 1)
            print(f"Epoch {epoch:2d}/{args.epochs} train_loss: {avg_loss:.4f}")
            print_params(f"Epoch {epoch:d}")
            
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(p4_model.state_dict(), "checkpoints/p4_model_p4p_filterbank.pt")
        print("  [SAVED] Saved learnable CI model -> checkpoints/p4_model_p4p_filterbank.pt")

    # 4. Evaluation on test set
    if os.path.exists("checkpoints/p4_model_p4p_filterbank.pt") and args.mode != "dry_run":
        p4_model.load_state_dict(torch.load("checkpoints/p4_model_p4p_filterbank.pt", map_location=device))
        print("Resumed best learnable CI model from checkpoints/p4_model_p4p_filterbank.pt")
        
    p4_model.eval()
    
    print(f"\nRunning evaluation on test split...")
    all_results = []
    total_cer_edits = 0; total_cer_chars = 0
    total_wer_edits = 0; total_wer_words = 0
    exact_match = 0
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Eval", unit="batch"):
            ys, labels, y_lens, label_lens, sentences, uids = batch
            ys = ys.to(device)
            
            vocoded, _ = p4_model(ys, y_lens)
            log_mel_orig = log_mel_extractor(ys)
            log_mel_voc = log_mel_extractor(vocoded)
            
            t_len = min(log_mel_orig.shape[-1], log_mel_voc.shape[-1])
            feat_orig = log_mel_orig[:, :, :t_len].transpose(1, 2)
            feat_voc = log_mel_voc[:, :, :t_len].transpose(1, 2)
            features = torch.stack([feat_orig, feat_voc], dim=2)
            
            logits = listener(features)
            
            # Compute frame lengths for decoding
            feat_lens = []
            for y_len in y_lens:
                n_frames = compute_stft_frames(y_len.item(), hop_length=160, win_length=400, center=True)
                n_frames = max(1, min(n_frames, t_len))
                feat_lens.append(n_frames)
            
            decoded = greedy_decode_batch(logits, lengths=feat_lens, blank_id=0)
            
            for pred_ids, ref_text, uid in zip(decoded, sentences, uids):
                pred_text = ids_to_text(pred_ids, chars)
                
                cer_e, cer_n = compute_cer_str(pred_text, ref_text)
                wer_e, wer_n = compute_wer(pred_text, ref_text)
                
                total_cer_edits += cer_e; total_cer_chars += cer_n
                total_wer_edits += wer_e; total_wer_words += wer_n
                if pred_text.strip() == ref_text.strip():
                    exact_match += 1
                    
                all_results.append({
                    "uid": uid,
                    "reference": ref_text,
                    "predicted": pred_text,
                    "cer": round(cer_e / cer_n, 4),
                    "wer": round(wer_e / wer_n, 4),
                    "exact": int(pred_text.strip() == ref_text.strip())
                })
                
    final_cer = total_cer_edits / max(total_cer_chars, 1)
    final_wer = total_wer_edits / max(total_wer_words, 1)
    sent_acc = exact_match / max(len(all_results), 1)
    
    print(f"\nFinal Results:")
    print(f"  CER: {final_cer*100:.2f}%")
    print(f"  WER: {final_wer*100:.2f}%")
    print(f"  Sentence Acc: {sent_acc*100:.2f}%")
    
    csv_filename = "results_p4_p4p_filterbank.csv"
    with open(csv_filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["uid", "reference", "predicted", "cer", "wer", "exact"])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"Saved results -> {csv_filename}")
        
    print("\n[DONE] P4 processing script complete.")

if __name__ == "__main__":
    main()