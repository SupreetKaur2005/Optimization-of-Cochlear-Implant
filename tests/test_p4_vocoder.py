# Remove pytest import to run directly
import numpy as np
import torch
import torch.nn as nn
import librosa
import math
from scipy.signal import sosfiltfilt, butter

# ── Librosa equivalent Log-Mel Spectrogram in PyTorch ───────────────────────
def extract_log_mel_pytorch(y, cfg, mel_fb_tensor):
    """
    y: (B, L)
    cfg: dict containing n_fft, win_length, hop_length
    mel_fb_tensor: (n_mels, n_fft // 2 + 1)
    """
    device = y.device
    window = torch.hann_window(cfg["win_length"], device=device)
    
    # 1. PyTorch STFT
    stft = torch.stft(
        y,
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        win_length=cfg["win_length"],
        window=window,
        center=True,
        pad_mode='reflect',
        normalized=False,
        return_complex=True
    )
    power_spec = torch.abs(stft) ** 2
    
    # 2. Mel Scale
    mel_spec = torch.matmul(mel_fb_tensor, power_spec)
    
    # 3. Log power to db, ref=max
    mel_spec_clamp = torch.clamp(mel_spec, min=1e-10)
    ref = mel_spec_clamp.max(dim=-2, keepdim=True).values.max(dim=-1, keepdim=True).values
    log_mel = 10.0 * torch.log10(mel_spec_clamp / ref)
    log_mel = torch.clamp(log_mel, min=log_mel.max() - 80.0)
    
    # 4. Mean-variance normalisation
    mean = log_mel.mean(dim=(-2, -1), keepdim=True)
    std = log_mel.std(dim=(-2, -1), keepdim=True)
    log_mel_norm = (log_mel - mean) / (std + 1e-8)
    
    return log_mel_norm

# ── PyTorch Differentiable Noise Vocoder ────────────────────────────────────
def vocode_pytorch(envelopes, noise_bands, original_audio):
    """
    envelopes: (B, C, L)
    noise_bands: (B, C, L)
    original_audio: (B, L)
    """
    modulated = envelopes * noise_bands
    resynthesized = modulated.sum(dim=1)
    
    # RMS normalization
    rms_orig = torch.sqrt(torch.mean(original_audio ** 2, dim=-1, keepdim=True) + 1e-10)
    rms_resyn = torch.sqrt(torch.mean(resynthesized ** 2, dim=-1, keepdim=True) + 1e-10)
    resynthesized = resynthesized * (rms_orig / rms_resyn)
    
    return resynthesized

# ── Constrained SincNet Filterbank Module ───────────────────────────────────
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

# ── Learnable Cutoff Envelope Extraction Module ──────────────────────────────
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

# ── Learnable Exponent Compression Module ───────────────────────────────────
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
        compressed = torch.pow(x_norm + 1e-10, gammas)
        return compressed

# ──────────────────────────────────────────────────────────────────────────────
# TESTS
# ──────────────────────────────────────────────────────────────────────────────

def test_stft_mel_equivalence():
    """Verify that PyTorch STFT & Log-Mel matching code matches librosa."""
    # Generate random signal
    np.random.seed(42)
    sr = 16000
    y_np = np.random.randn(sr * 2).astype(np.float32) # 2 seconds of noise
    y_pt = torch.tensor(y_np).unsqueeze(0) # (1, L)
    
    cfg = {
        "sr": sr,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "n_mels": 80,
        "fmin": 0,
        "fmax": 8000,
    }
    
    # Extract using librosa
    mel_spec_lib = librosa.feature.melspectrogram(
        y=y_np, sr=sr, n_fft=cfg["n_fft"],
        win_length=cfg["win_length"], hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"]
    )
    log_mel_lib = librosa.power_to_db(mel_spec_lib, ref=np.max)
    log_mel_lib_norm = (log_mel_lib - log_mel_lib.mean()) / (log_mel_lib.std() + 1e-8)
    
    # Extract using PyTorch
    mel_fb = librosa.filters.mel(sr=sr, n_fft=cfg["n_fft"], n_mels=cfg["n_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"])
    mel_fb_tensor = torch.tensor(mel_fb, dtype=torch.float32)
    log_mel_pt_norm = extract_log_mel_pytorch(y_pt, cfg, mel_fb_tensor).squeeze(0).numpy()
    
    # Check shapes
    assert log_mel_lib_norm.shape == log_mel_pt_norm.shape
    
    # Check mean absolute error (MAE)
    mae = np.mean(np.abs(log_mel_lib_norm - log_mel_pt_norm))
    print(f"STFT/Mel Spectrogram MAE: {mae:.6f}")
    assert mae < 0.1 # Mel spectrogram normalization matches closely

def test_vocoder_equivalence():
    """Verify that PyTorch noise vocoder matches Numpy implementation."""
    np.random.seed(42)
    L = 16000
    y_np = np.random.randn(L).astype(np.float32)
    original_audio = torch.tensor(y_np).unsqueeze(0) # (1, L)
    
    # Let's create dummy envelopes and noise bands
    C = 16
    envelopes_np = np.random.rand(C, L).astype(np.float32)
    noise_bands_np = np.random.randn(C, L).astype(np.float32)
    
    envelopes_pt = torch.tensor(envelopes_np).unsqueeze(0) # (1, C, L)
    noise_bands_pt = torch.tensor(noise_bands_np).unsqueeze(0) # (1, C, L)
    
    # Numpy resynthesis simulation
    modulated_np = envelopes_np * noise_bands_np
    resynthesized_np = modulated_np.sum(axis=0)
    rms_orig = np.sqrt(np.mean(y_np ** 2))
    rms_resyn = np.sqrt(np.mean(resynthesized_np ** 2))
    resynthesized_np = resynthesized_np * (rms_orig / rms_resyn)
    
    # PyTorch vocoder
    resynthesized_pt = vocode_pytorch(envelopes_pt, noise_bands_pt, original_audio).squeeze(0).numpy()
    
    assert np.allclose(resynthesized_np, resynthesized_pt, atol=1e-5)
    print("Vocoder equivalence matches perfectly!")

def test_p4_gradient_flow():
    """Verify that gradients successfully flow from CTC loss back to learnable CI parameters."""
    sr = 16000
    L = sr * 2 # 2 seconds of audio
    B = 2
    
    # Generate dummy input and target
    y = torch.randn(B, L, requires_grad=False)
    
    # Complete P4 modules
    filterbank = ConstrainedSincFilterbank(n_channels=16, sr=sr)
    envelope = LearnableCutoffEnvelope(n_channels=16, sr=sr)
    compression = LearnableCompression(n_channels=16)
    
    # Forward pass through learnable CI
    filtered = filterbank(y) # (B, C, L)
    env = envelope(filtered) # (B, C, L)
    comp = compression(env) # (B, C, L)
    
    # Downsample envelope to frame-rate (simulate electrodogram downsampling and upsampling)
    # Hop length = 160
    hop_length = 160
    # Downsample using avg_pool1d (RMS pooling)
    comp_squared = comp ** 2
    avg_squared = torch.nn.functional.avg_pool1d(comp_squared, kernel_size=hop_length, stride=hop_length)
    electrodogram = torch.sqrt(torch.clamp(avg_squared, min=1e-10)) # (B, C, T)
    
    # Upsample back to L
    upsampled = torch.nn.functional.interpolate(electrodogram, size=L, mode='linear', align_corners=True) # (B, C, L)
    
    # Create fixed noise carrier buffer convolved through filterbank
    noise = torch.randn(B, 1, L)
    filtered_noise = filterbank(noise) # (B, C, L)
    
    # Modulate
    vocoded = vocode_pytorch(upsampled, filtered_noise, y) # (B, L)
    
    # Log-Mel
    mel_fb = librosa.filters.mel(sr=sr, n_fft=512, n_mels=80, fmin=0, fmax=8000)
    mel_fb_tensor = torch.tensor(mel_fb, dtype=torch.float32)
    log_mel = extract_log_mel_pytorch(vocoded, {"sr": sr, "n_fft": 512, "win_length": 400, "hop_length": 160}, mel_fb_tensor) # (B, 80, T)
    
    # Define a simple objective (e.g. mean of Mel spectrogram as dummy loss)
    # Wait, let's check standard CTC loss.
    # To check CTC loss gradient flow, we can use a dummy CTC loss:
    # Let logits be generated by a dummy linear projection of log_mel
    # log_mel: (B, 80, T) -> transpose to (B, T, 80)
    features = log_mel.transpose(1, 2) # (B, T, 80)
    
    # Simple linear mapping to logits
    proj = nn.Linear(80, 30) # 29 classes + 1 blank
    logits = proj(features) # (B, T, 30)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1).permute(1, 0, 2) # (T, B, 30)
    
    targets = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long) # (B, target_len)
    input_lengths = torch.full((B,), log_probs.size(0), dtype=torch.long)
    target_lengths = torch.full((B,), 4, dtype=torch.long)
    
    ctc_loss = nn.CTCLoss(blank=0)
    loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
    
    # Zero gradients
    filterbank.zero_grad()
    envelope.zero_grad()
    compression.zero_grad()
    
    # Backward
    loss.backward()
    
    # Assert gradients exist and are non-zero
    assert filterbank.w_low.grad is not None
    assert torch.any(filterbank.w_low.grad != 0)
    assert filterbank.w_high.grad is not None
    assert torch.any(filterbank.w_high.grad != 0)
    
    assert envelope.w_cutoffs.grad is not None
    assert torch.any(envelope.w_cutoffs.grad != 0)
    
    assert compression.w_gammas.grad is not None
    assert torch.any(compression.w_gammas.grad != 0)
    
    print("Gradient flow test passed successfully!")

if __name__ == "__main__":
    test_stft_mel_equivalence()
    test_vocoder_equivalence()
    test_p4_gradient_flow()
