import os
import sys
import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
import soundfile as sf
import librosa
from pathlib import Path
from tqdm import tqdm
from scipy.signal import sosfiltfilt, butter

# Ensure sibling files in src are importable
sys.path.insert(0, os.path.dirname(__file__))
from p2_processing import (
    CONFIG,
    build_mel_filterbank,
    apply_pre_emphasis,
    extract_envelope,
    compress_dynamic_range,
    resynthesize_noise_vocoder,
)
from p1_processing import extract_log_mel_from_y

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
P1_DIR = BASE_DIR / "processed-p1" / "timit" / "train"
WAV_DIR = BASE_DIR / "TIMIT" / "TRAIN"
CHECKPOINT = BASE_DIR / "checkpoints" / "asr_ctc_best.pt"
OUT_DIR = BASE_DIR / "results" / "p3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Vocab and Normalization helpers (identical to P1/P2)
def char_vocab():
    return list("abcdefghijklmnopqrstuvwxyz '")

CHARS = char_vocab()
CHAR2ID = {c: i + 1 for i, c in enumerate(CHARS)}
ALLOWED_CHARS = set(CHARS)

def normalize_text(text: str) -> str:
    lowered = text.lower()
    filtered = "".join(c for c in lowered if c in ALLOWED_CHARS)
    return " ".join(filtered.replace("'", " ").split())

def ids_to_text(ids, chars=CHARS):
    raw = "".join(chars[i - 1] for i in ids if 1 <= i <= len(chars))
    cleaned = raw.replace("'", " ")
    return " ".join(cleaned.split())

def greedy_decode_batch(logits_batch, blank_id=0):
    preds = torch.argmax(logits_batch, dim=-1).cpu().tolist()
    decoded = []
    for pred_seq in preds:
        out, prev = [], None
        for p in pred_seq:
            if p != prev and p != blank_id:
                out.append(p)
            prev = p
        decoded.append(out)
    return decoded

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

def compute_cer_str(pred_text, ref_text):
    return levenshtein(list(pred_text), list(ref_text)), max(len(ref_text), 1)

def find_transcript(wav_path: str) -> str | None:
    base = os.path.splitext(wav_path)[0]
    for ext in (".TXT", ".txt"):
        candidate = base + ext
        if os.path.exists(candidate):
            with open(candidate, "r") as f:
                return f.read().strip()
    return None

# Upsample helper for Channel 0 log-mel
def upsample_electrodogram(electrodogram: np.ndarray, target_channels: int = 80) -> np.ndarray:
    x = torch.tensor(electrodogram, dtype=torch.float32).unsqueeze(0)  # (1, C, T)
    x = F.interpolate(x.unsqueeze(0), size=(target_channels, x.shape[-1]), mode="bilinear", align_corners=False)
    x = x.squeeze(0).squeeze(0)  # (80, T)
    return x.permute(1, 0).numpy()  # (T, 80)

# Load matched files for optimization
def load_matched_files(max_files=120):
    p1_files = {f.stem: f for f in P1_DIR.glob("*.npz")}
    wav_files = {f.stem: f for f in WAV_DIR.rglob("*.WAV")}
    
    sentence_to_p1key = {}
    for full_key in p1_files.keys():
        sentence_id = full_key.split("_")[-1]
        sentence_to_p1key[sentence_id] = full_key
    
    sentence2_to_p1key = {}
    for full_key in p1_files.keys():
        parts = full_key.split("_")
        if len(parts) >= 2:
            two_seg = "_".join(parts[-2:])
            sentence2_to_p1key[two_seg] = full_key
            
    matched = []
    for wav_stem, wav_path in wav_files.items():
        p1_key = None
        if wav_stem in sentence_to_p1key:
            p1_key = sentence_to_p1key[wav_stem]
        elif wav_stem in sentence2_to_p1key:
            p1_key = sentence2_to_p1key[wav_stem]
            
        if p1_key:
            matched.append((p1_files[p1_key], wav_path))
            
    return matched[:max_files]

MATCHED_FILES = load_matched_files(40)
print(f"Loaded {len(MATCHED_FILES)} matched train files for optimization.")

# Listener Model class definition (frozen weights)
class CNNBiLSTMCTC(nn.Module):
    def __init__(self, n_mels=80, vocab_size=29,
                 cnn_channels=(32, 64, 128),
                 lstm_hidden=384, lstm_layers=3, dropout=0.0,
                 in_channels=1):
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
            x = x.unsqueeze(1)
        else:
            B, T, C, F = x.shape
            x = x.permute(0, 2, 1, 3)
        x = self.cnn(x)
        _, C_out, T2, F2 = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(B, T2, C_out * F2)
        x, _ = self.lstm(x)
        x = self.lstm_norm(x)
        return self.fc(x)

# Load model onto target device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

state = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
if any(k.startswith("module.") for k in state.keys()):
    state = {k.replace("module.", ""): v for k, v in state.items()}

VOCAB_SIZE = state["fc.weight"].shape[0] - 1
IN_CHANNELS = state["cnn.0.weight"].shape[1] if "cnn.0.weight" in state else 1
print(f"Loaded frozen ASR listener model with in_channels={IN_CHANNELS}")

MODEL = CNNBiLSTMCTC(
    n_mels=80, vocab_size=VOCAB_SIZE,
    cnn_channels=(32, 64, 128), lstm_hidden=384,
    lstm_layers=3, dropout=0.0, in_channels=IN_CHANNELS,
).to(DEVICE)
MODEL.load_state_dict(state)
MODEL.eval()
for p in MODEL.parameters():
    p.requires_grad_(False)

# Spec config for P1 Mel feature extractor
SPEC_CFG_P1 = {
    "sr":         16_000,
    "n_fft":      512,
    "win_length": 400,
    "hop_length": 160,
    "n_mels":     80,
    "fmin":       0,
    "fmax":       8000,
}

# Optuna Objective: evaluate CER on subset
def evaluate_config(cfg: dict) -> float:
    sos_list, _ = build_mel_filterbank(
        cfg["n_channels"], cfg["fmin"], cfg["fmax"],
        cfg["sr"], cfg["filter_order"]
    )
    
    total_edits = 0
    total_chars = 0
    
    # Process one-by-one
    for _, wav_path in MATCHED_FILES:
        try:
            # 1. Read transcript
            raw_text = find_transcript(str(wav_path))
            if not raw_text:
                continue
            tokens = raw_text.strip().split()
            ref_sentence = normalize_text(" ".join(tokens[2:]) if len(tokens) > 2 else raw_text)
            
            # 2. Extract CI and Vocode
            y, sr = sf.read(str(wav_path))
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != cfg["sr"]:
                y = librosa.resample(y, orig_sr=sr, target_sr=cfg["sr"])
            
            # Extract Channel 0 log_mel of original WAV
            spec_cfg_ch = {
                "sr":         cfg["sr"],
                "n_fft":      512,
                "win_length": cfg["win_length"],
                "hop_length": cfg["hop_length"],
                "n_mels":     cfg["n_channels"],
                "fmin":       cfg["fmin"],
                "fmax":       cfg["fmax"],
            }
            log_mel = extract_log_mel_from_y(y, spec_cfg_ch)  # (C, T)
            feat_mel = upsample_electrodogram(log_mel, 80)    # (T, 80)
            
            # Extract Channel 1 80-mel of vocoded audio
            y_voc = resynthesize_noise_vocoder(y, cfg, sos_list)
            electrodogram = extract_log_mel_from_y(y_voc, SPEC_CFG_P1)  # (80, T)
            feat_elec = electrodogram.T                       # (T, 80)
            
            t_len = min(feat_mel.shape[0], feat_elec.shape[0])
            feat_mel = feat_mel[:t_len, :]
            feat_elec = feat_elec[:t_len, :]
            
            # Stacking to 2 channels: (T, 2, 80)
            features = np.stack([feat_mel, feat_elec], axis=1)
            
            # Pack batch of size 1 -> (1, T, 2, 80)
            feat_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            
            # Forward pass
            logits = MODEL(feat_tensor)
            decoded_seqs = greedy_decode_batch(logits, blank_id=0)
            pred_sentence = ids_to_text(decoded_seqs[0])
            
            # Levenshtein
            edits, chars_count = compute_cer_str(pred_sentence, ref_sentence)
            total_edits += edits
            total_chars += chars_count
            
        except Exception as e:
            continue
            
    mean_cer = total_edits / max(total_chars, 1)
    return mean_cer

def objective(trial):
    cfg = dict(CONFIG)
    
    # Suggest search range
    cfg["gamma"] = trial.suggest_float("gamma", 0.15, 0.75)
    cfg["n_channels"] = trial.suggest_int("n_channels", 8, 22)
    cfg["fmin"] = trial.suggest_float("fmin", 80.0, 450.0)
    cfg["env_lp_cutoff"] = trial.suggest_float("env_lp_cutoff", 150.0, 750.0)
    
    return evaluate_config(cfg)

if __name__ == "__main__":
    study = optuna.create_study(
        direction="minimize",  # We want to minimize Character Error Rate!
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="ASR_CI_Bayesian_Optimization"
    )
    
    print("\nRunning ASR-driven Bayesian Optimization (35 trials)...")
    print("This directly minimizes ASR character error rates on the validation train set.\n")
    
    study.optimize(objective, n_trials=35, show_progress_bar=True)
    
    best = study.best_trial
    print("\n" + "="*55)
    print("  ASR-DRIVEN OPTIMIZATION COMPLETE")
    print("="*55)
    print(f"  Best Validation CER : {best.value * 100:.2f}%")
    print("\n  Best parameters found:")
    for k, v in best.params.items():
        default = CONFIG.get(k, "N/A")
        print(f"    {k:20s}: {default} -> {v:.4f}")
        
    # Save the ASR-optimized parameters
    np.save(OUT_DIR / "bayesian_best_params_asr.npy", best.params)
    
    # Write them in readable format
    with open(OUT_DIR / "asr_best_params.txt", "w") as f:
        f.write("ASR-Driven Bayesian Optimised CI Parameters:\n")
        for k, v in best.params.items():
            f.write(f"{k}: {v:.4f}\n")
            
    print(f"\n  Saved best parameters to {OUT_DIR / 'asr_best_params.txt'}")
