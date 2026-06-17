# # -*- coding: utf-8 -*-
# """
# test_p1.py  —  Pipeline 1 Evaluation Script
# ============================================
# Runs the trained CNN+BiLSTM+CTC model on the TEST split and reports:
#   • CER  (Character Error Rate)
#   • WER  (Word Error Rate)
#   • Token Accuracy  (exact-match at token level)
#   • Sentence Accuracy (exact-match at utterance level)
#   • Per-sample predictions saved to results_p1.csv
#   • Loss curve / CER bar chart saved to test_p1_metrics.png

# Usage:
#     python test_p1.py

# Paths (edit if needed):
#     NPZ_DIR      — processed test .npz files
#     CHECKPOINT   — best model OR swa model
#     RESULTS_CSV  — where to write per-sample output
# """

# import os
# import sys
# import csv
# import random
# import numpy as np
# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# from torch.nn.utils.rnn import pad_sequence
# from pathlib import Path
# from tqdm import tqdm
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt

# # ── Reproducibility ───────────────────────────────────────────────────────────
# SEED = 42
# random.seed(SEED)
# np.random.seed(SEED)
# torch.manual_seed(SEED)

# # ─────────────────────────────────────────────────────────────────────────────
# # PATHS  — edit these if your layout differs
# # ─────────────────────────────────────────────────────────────────────────────
# NPZ_DIR      = "processed-p1/timit/test"   # test split npz folder
# CHECKPOINT   = "checkpoints/asr_ctc_best.pt"   # or asr_ctc_swa.pt
# RESULTS_CSV  = "results_p1.csv"
# METRICS_PNG  = "test_p1_metrics.png"

# # ─────────────────────────────────────────────────────────────────────────────
# # MODEL HYPER-PARAMS  — must match training exactly
# # ─────────────────────────────────────────────────────────────────────────────
# N_MELS       = 80
# CNN_CHANNELS = (32, 64, 128)
# LSTM_HIDDEN  = 384
# LSTM_LAYERS  = 3
# DROPOUT      = 0.0        # disable dropout at inference
# BATCH_SIZE   = 16

# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # ─────────────────────────────────────────────────────────────────────────────
# # VOCABULARY  (mirrors data/text.py — inline so script is self-contained)
# # ─────────────────────────────────────────────────────────────────────────────
# def char_vocab():
#     return list("abcdefghijklmnopqrstuvwxyz '")

# ALLOWED_CHARS = set(char_vocab())

# def normalize_text(text: str) -> str:
#     """Normalise reference text: lowercase, keep only allowed chars,
#     then replace apostrophe with space and collapse whitespace so
#     reference and hypothesis are compared on the same surface form."""
#     lowered = text.lower()
#     filtered = "".join(c for c in lowered if c in ALLOWED_CHARS)
#     return " ".join(filtered.replace("'", " ").split())

# def ids_to_text(ids, chars):
#     """Convert token ids back to text. Treat apostrophe as space if
#     the vocab uses apostrophe for word boundaries (common CTC artifact)."""
#     raw = "".join(chars[i - 1] for i in ids if 1 <= i <= len(chars))
#     # If apostrophe was learned as word separator instead of space, normalise it
#     cleaned = raw.replace("'", " ")
#     return " ".join(cleaned.split())  # collapse multiple spaces

# # ─────────────────────────────────────────────────────────────────────────────
# # MODEL  (exact replica of training definition)
# # ─────────────────────────────────────────────────────────────────────────────
# class CNNBiLSTMCTC(nn.Module):
#     def __init__(self, n_mels=80, vocab_size=29,
#                  cnn_channels=(32, 64, 128),
#                  lstm_hidden=384, lstm_layers=3, dropout=0.0):
#         super().__init__()
#         cnn_blocks = []
#         in_ch = 1
#         for out_ch in cnn_channels:
#             cnn_blocks += [
#                 nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
#                 nn.BatchNorm2d(out_ch),
#                 nn.ReLU(inplace=True),
#                 nn.Dropout2d(dropout),
#                 nn.MaxPool2d(kernel_size=(1, 2)),
#             ]
#             in_ch = out_ch
#         self.cnn      = nn.Sequential(*cnn_blocks)
#         freq_out      = n_mels // (2 ** len(cnn_channels))
#         self.flat_dim = cnn_channels[-1] * freq_out
#         self.lstm = nn.LSTM(
#             input_size=self.flat_dim,
#             hidden_size=lstm_hidden,
#             num_layers=lstm_layers,
#             batch_first=True,
#             bidirectional=True,
#             dropout=0.0,
#         )
#         self.lstm_norm = nn.LayerNorm(lstm_hidden * 2)
#         self.fc = nn.Linear(lstm_hidden * 2, vocab_size + 1)

#     def forward(self, x):
#         B, T, F = x.shape
#         x = x.unsqueeze(1)
#         x = self.cnn(x)
#         _, C, T2, F2 = x.shape
#         x = x.permute(0, 2, 1, 3).contiguous().view(B, T2, C * F2)
#         x, _ = self.lstm(x)
#         x = self.lstm_norm(x)
#         return self.fc(x)

# # ─────────────────────────────────────────────────────────────────────────────
# # DATASET
# # ─────────────────────────────────────────────────────────────────────────────
# class TIMITTestDataset(Dataset):
#     def __init__(self, paths, chars):
#         self.paths   = paths
#         self.char2id = {c: i + 1 for i, c in enumerate(chars)}

#     def __len__(self):
#         return len(self.paths)

#     def __getitem__(self, idx):
#         data    = np.load(self.paths[idx], allow_pickle=True)
#         log_mel = data["log_mel"].astype(np.float32).T          # (T, 80)
#         raw     = str(data["transcript"])
#         tokens  = raw.strip().split()
#         sentence = normalize_text(" ".join(tokens[2:]) if len(tokens) > 2 else raw)
#         label   = [self.char2id[c] for c in sentence if c in self.char2id]
#         uid     = Path(self.paths[idx]).stem
#         return (torch.tensor(log_mel, dtype=torch.float32),
#                 torch.tensor(label,   dtype=torch.long),
#                 sentence, uid)


# def collate_fn(batch):
#     mels, labels, sentences, uids = zip(*batch)
#     mel_lens   = torch.tensor([m.shape[0] for m in mels],   dtype=torch.long)
#     label_lens = torch.tensor([l.shape[0] for l in labels], dtype=torch.long)
#     mels_pad   = pad_sequence(mels,   batch_first=True)
#     labels_pad = pad_sequence(labels, batch_first=True)
#     return mels_pad, labels_pad, mel_lens, label_lens, list(sentences), list(uids)

# # ─────────────────────────────────────────────────────────────────────────────
# # DECODING
# # ─────────────────────────────────────────────────────────────────────────────
# def greedy_decode_batch(logits_batch, blank_id=0):
#     """
#     logits_batch : (B, T, V+1)
#     Returns list of decoded token-id lists.
#     """
#     preds = torch.argmax(logits_batch, dim=-1).cpu().tolist()
#     decoded = []
#     for pred_seq in preds:
#         out, prev = [], None
#         for p in pred_seq:
#             if p != prev and p != blank_id:
#                 out.append(p)
#             prev = p
#         decoded.append(out)
#     return decoded

# # ─────────────────────────────────────────────────────────────────────────────
# # LEVENSHTEIN
# # ─────────────────────────────────────────────────────────────────────────────
# def levenshtein(a, b):
#     m, n = len(a), len(b)
#     dp = list(range(n + 1))
#     for i in range(1, m + 1):
#         prev, dp[0] = dp[0], i
#         for j in range(1, n + 1):
#             temp = dp[j]
#             dp[j] = prev if a[i-1] == b[j-1] else 1 + min(prev, dp[j], dp[j-1])
#             prev = temp
#     return dp[n]

# def compute_wer(pred_text: str, ref_text: str):
#     pred_words = pred_text.split()
#     ref_words  = ref_text.split()
#     edits = levenshtein(pred_words, ref_words)
#     return edits, max(len(ref_words), 1)

# def compute_cer_str(pred_text: str, ref_text: str):
#     edits = levenshtein(list(pred_text), list(ref_text))
#     return edits, max(len(ref_text), 1)

# # ─────────────────────────────────────────────────────────────────────────────
# # MAIN EVALUATION
# # ─────────────────────────────────────────────────────────────────────────────
# def main():
#     print("=" * 60)
#     print("  Pipeline 1 — Test Evaluation")
#     print("=" * 60)
#     print(f"  Device     : {DEVICE}")
#     print(f"  NPZ dir    : {NPZ_DIR}")
#     print(f"  Checkpoint : {CHECKPOINT}")
#     print()

#     # ── Collect test files ────────────────────────────────────────────────────
#     paths = sorted(str(p) for p in Path(NPZ_DIR).rglob("*.npz"))
#     if not paths:
#         sys.exit(f"[ERROR] No .npz files found in: {NPZ_DIR}")
#     print(f"  Found {len(paths)} test utterances")

#     chars    = char_vocab()
#     # Training used vocab_size=len(chars)=29, so fc output = 29+1 = 30 (blank at 0)
#     # Verify: checkpoint fc.weight shape [30, 768] -> vocab_size=29 ✓
#     VOCAB_SIZE = len(chars)   # 29 chars -> model fc = 30 outputs (29 + 1 blank)
#     blank_id   = 0            # CTC blank = index 0 (matches training)

#     dataset = TIMITTestDataset(paths, chars)
#     loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
#                          collate_fn=collate_fn, num_workers=0)

#     # ── Load model ────────────────────────────────────────────────────────────
#     model = CNNBiLSTMCTC(
#         n_mels=N_MELS,
#         vocab_size=VOCAB_SIZE,
#         cnn_channels=CNN_CHANNELS,
#         lstm_hidden=LSTM_HIDDEN,
#         lstm_layers=LSTM_LAYERS,
#         dropout=DROPOUT,
#     ).to(DEVICE)

#     if not os.path.exists(CHECKPOINT):
#         # Try SWA model as fallback
#         alt = CHECKPOINT.replace("asr_ctc_best.pt", "asr_ctc_swa.pt")
#         if os.path.exists(alt):
#             print(f"  [INFO] Best checkpoint not found, loading SWA: {alt}")
#             CHECKPOINT_LOAD = alt
#         else:
#             sys.exit(f"[ERROR] No checkpoint found at {CHECKPOINT} or {alt}")
#     else:
#         CHECKPOINT_LOAD = CHECKPOINT

#     state = torch.load(CHECKPOINT_LOAD, map_location=DEVICE, weights_only=True)
#     # Handle AveragedModel wrapper if needed
#     if any(k.startswith("module.") for k in state.keys()):
#         state = {k.replace("module.", ""): v for k, v in state.items()}

#     # Auto-detect vocab size from checkpoint fc layer to avoid size mismatch
#     ckpt_vocab = state["fc.weight"].shape[0] - 1   # fc output = vocab+1 (blank at 0)
#     if ckpt_vocab != VOCAB_SIZE:
#         print(f"  [INFO] Rebuilding model: script vocab={VOCAB_SIZE} -> checkpoint vocab={ckpt_vocab}")
#         VOCAB_SIZE = ckpt_vocab
#         model = CNNBiLSTMCTC(
#             n_mels=N_MELS, vocab_size=VOCAB_SIZE,
#             cnn_channels=CNN_CHANNELS, lstm_hidden=LSTM_HIDDEN,
#             lstm_layers=LSTM_LAYERS, dropout=DROPOUT,
#         ).to(DEVICE)

#     model.load_state_dict(state)
#     model.eval()
#     print(f"  Loaded weights from: {CHECKPOINT_LOAD}  (vocab_size={VOCAB_SIZE})")
#     print()

#     # ── Inference loop ────────────────────────────────────────────────────────
#     all_results = []
#     total_cer_edits = 0; total_cer_chars = 0
#     total_wer_edits = 0; total_wer_words = 0
#     exact_match     = 0

#     with torch.no_grad():
#         for batch in tqdm(loader, desc="Evaluating", unit="batch"):
#             mels, labels, mel_lens, label_lens, sentences, uids = batch
#             mels = mels.to(DEVICE)

#             logits   = model(mels)           # (B, T, V+1)
#             decoded  = greedy_decode_batch(logits, blank_id=blank_id)

#             for i, (pred_ids, ref_text, uid) in enumerate(zip(decoded, sentences, uids)):
#                 pred_text = ids_to_text(pred_ids, chars)

#                 cer_e, cer_n = compute_cer_str(pred_text, ref_text)
#                 wer_e, wer_n = compute_wer(pred_text, ref_text)

#                 total_cer_edits += cer_e;  total_cer_chars += cer_n
#                 total_wer_edits += wer_e;  total_wer_words += wer_n
#                 if pred_text.strip() == ref_text.strip():
#                     exact_match += 1

#                 all_results.append({
#                     "uid":       uid,
#                     "reference": ref_text,
#                     "predicted": pred_text,
#                     "cer":       round(cer_e / cer_n, 4),
#                     "wer":       round(wer_e / wer_n, 4),
#                     "exact":     int(pred_text.strip() == ref_text.strip()),
#                 })

#     n = len(all_results)
#     final_cer  = total_cer_edits / max(total_cer_chars, 1)
#     final_wer  = total_wer_edits / max(total_wer_words, 1)
#     sent_acc   = exact_match / max(n, 1)

#     # ── Print summary ─────────────────────────────────────────────────────────
#     print()
#     print("=" * 60)
#     print("  EVALUATION RESULTS — Pipeline 1 (Normal Hearing)")
#     print("=" * 60)
#     print(f"  Utterances evaluated : {n}")
#     print(f"  CER  (lower = better)      : {final_cer * 100:.2f}%")
#     print(f"  WER  (lower = better)      : {final_wer * 100:.2f}%")
#     print(f"  Sentence Accuracy    : {sent_acc * 100:.2f}%")
#     print(f"  Exact matches        : {exact_match}/{n}")
#     print("=" * 60)

#     # ── Sample predictions ────────────────────────────────────────────────────
#     print("\n  Sample Predictions (first 5):")
#     for r in all_results[:5]:
#         print(f"  [{r['uid']}]")
#         print(f"    REF : {r['reference']}")
#         print(f"    HYP : {r['predicted']}")
#         print(f"    CER : {r['cer']*100:.1f}%  WER : {r['wer']*100:.1f}%")
#         print()

#     # ── Save CSV ──────────────────────────────────────────────────────────────
#     with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
#         writer = csv.DictWriter(f, fieldnames=["uid", "reference", "predicted", "cer", "wer", "exact"])
#         writer.writeheader()
#         writer.writerows(all_results)
#     print(f"  Per-sample results -> {RESULTS_CSV}")

#     # ── CER distribution plot ─────────────────────────────────────────────────
#     cers = [r["cer"] for r in all_results]
#     wers = [r["wer"] for r in all_results]

#     fig, axes = plt.subplots(1, 3, figsize=(15, 5))
#     fig.suptitle("Pipeline 1 — Test Set Evaluation Metrics", fontsize=14, fontweight="bold")

#     # CER histogram
#     axes[0].hist(cers, bins=30, color="steelblue", edgecolor="white", linewidth=0.5)
#     axes[0].axvline(final_cer, color="red", linestyle="--", linewidth=2,
#                     label=f"Mean CER = {final_cer*100:.1f}%")
#     axes[0].set_title("CER Distribution")
#     axes[0].set_xlabel("CER")
#     axes[0].set_ylabel("Count")
#     axes[0].legend()
#     axes[0].grid(alpha=0.3)

#     # WER histogram
#     axes[1].hist(wers, bins=30, color="darkorange", edgecolor="white", linewidth=0.5)
#     axes[1].axvline(final_wer, color="red", linestyle="--", linewidth=2,
#                     label=f"Mean WER = {final_wer*100:.1f}%")
#     axes[1].set_title("WER Distribution")
#     axes[1].set_xlabel("WER")
#     axes[1].set_ylabel("Count")
#     axes[1].legend()
#     axes[1].grid(alpha=0.3)

#     # Summary bar chart
#     metrics = ["CER", "WER", "Sent Acc"]
#     values  = [final_cer * 100, final_wer * 100, sent_acc * 100]
#     colors  = ["steelblue", "darkorange", "seagreen"]
#     bars = axes[2].bar(metrics, values, color=colors, edgecolor="white", linewidth=0.8)
#     for bar, val in zip(bars, values):
#         axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
#                      f"{val:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
#     axes[2].set_title("Summary Metrics")
#     axes[2].set_ylabel("Percentage (%)")
#     axes[2].set_ylim(0, max(values) * 1.2 + 5)
#     axes[2].grid(alpha=0.3, axis="y")

#     plt.tight_layout()
#     plt.savefig(METRICS_PNG, dpi=150)
#     plt.close(fig)
#     print(f"  Metrics plot       -> {METRICS_PNG}")
#     print("\nEvaluation complete.")


# if __name__ == "__main__":
#     main()

# -*- coding: utf-8 -*-
"""
test_p1.py  —  Pipeline 1 Evaluation Script
============================================
Runs the trained CNN+BiLSTM+CTC model on the TEST split and reports:
  • CER  (Character Error Rate)
  • WER  (Word Error Rate)
  • Token Accuracy  (exact-match at token level)
  • Sentence Accuracy (exact-match at utterance level)
  • Per-sample predictions saved to results_p1.csv
  • 8 individual metric plots displayed and saved to test_p1_metrics_0N_*.png

Usage:
    python test_p1.py

Paths (edit if needed):
    NPZ_DIR      — processed test .npz files
    CHECKPOINT   — best model OR swa model
    RESULTS_CSV  — where to write per-sample output
"""

import os
import sys
import csv
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter
from collections import defaultdict

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  — edit these if your layout differs
# ─────────────────────────────────────────────────────────────────────────────
NPZ_DIR      = "processed-p1/timit/test"   # test split npz folder
CHECKPOINT   = "checkpoints/asr_ctc_best.pt"   # or asr_ctc_swa.pt
RESULTS_CSV  = "results/p1/results_p1.csv"
METRICS_PNG  = "results/p1/test_p1_metrics.png"

# ─────────────────────────────────────────────────────────────────────────────
# MODEL HYPER-PARAMS  — must match training exactly
# ─────────────────────────────────────────────────────────────────────────────
N_MELS       = 80
CNN_CHANNELS = (32, 64, 128)
LSTM_HIDDEN  = 384
LSTM_LAYERS  = 3
DROPOUT      = 0.0        # disable dropout at inference
BATCH_SIZE   = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────────────────
# VOCABULARY  (mirrors data/text.py — inline so script is self-contained)
# ─────────────────────────────────────────────────────────────────────────────
def char_vocab():
    return list("abcdefghijklmnopqrstuvwxyz '")

ALLOWED_CHARS = set(char_vocab())

def normalize_text(text: str) -> str:
    """Normalise reference text: lowercase, keep only allowed chars,
    then replace apostrophe with space and collapse whitespace so
    reference and hypothesis are compared on the same surface form."""
    lowered = text.lower()
    filtered = "".join(c for c in lowered if c in ALLOWED_CHARS)
    return " ".join(filtered.replace("'", " ").split())

def ids_to_text(ids, chars):
    """Convert token ids back to text. Treat apostrophe as space if
    the vocab uses apostrophe for word boundaries (common CTC artifact)."""
    raw = "".join(chars[i - 1] for i in ids if 1 <= i <= len(chars))
    # If apostrophe was learned as word separator instead of space, normalise it
    cleaned = raw.replace("'", " ")
    return " ".join(cleaned.split())  # collapse multiple spaces

# ─────────────────────────────────────────────────────────────────────────────
# MODEL  (exact replica of training definition)
# ─────────────────────────────────────────────────────────────────────────────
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
            x = x.unsqueeze(1)                                        # (B, 1, T, 80)
        else:
            B, T, C, F = x.shape
            x = x.permute(0, 2, 1, 3)                                 # (B, C, T, 80)
        x = self.cnn(x)                                           # (B, C, T, F')
        _, C_out, T2, F2 = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(B, T2, C_out * F2)
        x, _ = self.lstm(x)
        x = self.lstm_norm(x)
        return self.fc(x)

# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────
class TIMITTestDataset(Dataset):
    def __init__(self, paths, chars, in_channels=1):
        self.paths       = paths
        self.char2id     = {c: i + 1 for i, c in enumerate(chars)}
        self.in_channels = in_channels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        data    = np.load(self.paths[idx], allow_pickle=True)
        if self.in_channels == 2:
            log_mel = data["log_mel"].astype(np.float32)         # (80, T)
            elec    = data["electrodogram"].astype(np.float32)   # (80, T)
            t_len   = min(log_mel.shape[1], elec.shape[1])
            log_mel = log_mel[:, :t_len]
            elec    = elec[:, :t_len]
            feat    = np.stack([log_mel, elec], axis=0)          # (2, 80, T)
            feat    = feat.transpose(2, 0, 1)                    # (T, 2, 80)
        else:
            key = "log_mel" if "log_mel" in data else list(data.keys())[0]
            feat = data[key].astype(np.float32).T               # (T, 80)
        raw     = str(data["transcript"])
        tokens  = raw.strip().split()
        sentence = normalize_text(" ".join(tokens[2:]) if len(tokens) > 2 else raw)
        label   = [self.char2id[c] for c in sentence if c in self.char2id]
        uid     = Path(self.paths[idx]).stem
        return (torch.tensor(feat, dtype=torch.float32),
                torch.tensor(label,   dtype=torch.long),
                sentence, uid)


def collate_fn(batch):
    mels, labels, sentences, uids = zip(*batch)
    mel_lens   = torch.tensor([m.shape[0] for m in mels],   dtype=torch.long)
    label_lens = torch.tensor([l.shape[0] for l in labels], dtype=torch.long)
    mels_pad   = pad_sequence(mels,   batch_first=True)
    labels_pad = pad_sequence(labels, batch_first=True)
    return mels_pad, labels_pad, mel_lens, label_lens, list(sentences), list(uids)

# ─────────────────────────────────────────────────────────────────────────────
# DECODING
# ─────────────────────────────────────────────────────────────────────────────
def greedy_decode_batch(logits_batch, lengths=None, blank_id=0):
    """
    logits_batch : (B, T, V+1)
    lengths      : list or tensor of actual lengths per sample (optional)
    Returns list of decoded token-id lists.
    """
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

# ─────────────────────────────────────────────────────────────────────────────
# LEVENSHTEIN
# ─────────────────────────────────────────────────────────────────────────────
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

def compute_wer(pred_text: str, ref_text: str):
    pred_words = pred_text.split()
    ref_words  = ref_text.split()
    edits = levenshtein(pred_words, ref_words)
    return edits, max(len(ref_words), 1)

def compute_cer_str(pred_text: str, ref_text: str):
    edits = levenshtein(list(pred_text), list(ref_text))
    return edits, max(len(ref_text), 1)

# ─────────────────────────────────────────────────────────────────────────────
# INDIVIDUAL METRICS PLOTS  (one file per chart)
# ─────────────────────────────────────────────────────────────────────────────
def _base_style():
    """Apply shared rcParams for all plots."""
    plt.rcParams.update({
        "font.family":      "DejaVu Sans",
        "axes.facecolor":   "#FAFAFA",
        "figure.facecolor": "white",
        "axes.edgecolor":   "#D1D5DB",
        "axes.linewidth":   0.8,
        "axes.grid":        True,
        "grid.color":       "#E5E7EB",
        "grid.linewidth":   0.6,
        "grid.alpha":       1.0,
        "axes.axisbelow":   True,
        "xtick.color":      "#374151",
        "ytick.color":      "#374151",
        "xtick.labelsize":  10,
        "ytick.labelsize":  10,
        "axes.labelsize":   11,
        "axes.labelcolor":  "#1F2937",
        "axes.titlesize":   13,
        "axes.titleweight": "bold",
        "axes.titlecolor":  "#111827",
    })

BLUE   = "#2563EB"
ORANGE = "#EA580C"
GREEN  = "#16A34A"
PURPLE = "#7C3AED"
GREY   = "#6B7280"

pct_fmt  = FuncFormatter(lambda x, _: f"{x*100:.0f}%")
pct_fmtd = FuncFormatter(lambda x, _: f"{x:.0f}%")   # already ×100


def _save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.show()
    plt.close(fig)


def _stem(base_path, suffix):
    """Insert suffix before the .png extension."""
    p = base_path.rsplit(".", 1)
    return f"{p[0]}_{suffix}.png" if len(p) == 2 else f"{base_path}_{suffix}.png"


def save_metrics_plots(all_results, final_cer, final_wer, sent_acc, base_path):
    """
    Save each chart as its own PNG.  Returns list of saved paths.

    Files produced (base = test_p1_metrics):
        test_p1_metrics_01_cer_hist.png
        test_p1_metrics_02_wer_hist.png
        test_p1_metrics_03_summary_bar.png
        test_p1_metrics_04_utterance_type.png
        test_p1_metrics_05_dialect.png
        test_p1_metrics_06_cer_vs_wer.png
        test_p1_metrics_07_cumulative_cer.png
        test_p1_metrics_08_tier_pie.png
    """
    _base_style()

    # ── Shared arrays ─────────────────────────────────────────────────────────
    cers   = np.array([r["cer"]   for r in all_results])
    wers   = np.array([r["wer"]   for r in all_results])
    exacts = np.array([r["exact"] for r in all_results])

    def utype(uid):
        if "_SA" in uid: return "SA"
        if "_SI" in uid: return "SI"
        return "SX"

    sa_mask = np.array([utype(r["uid"]) == "SA" for r in all_results])
    si_mask = np.array([utype(r["uid"]) == "SI" for r in all_results])
    sx_mask = np.array([utype(r["uid"]) == "SX" for r in all_results])

    dialect_data = defaultdict(list)
    for r in all_results:
        dialect_data[r["uid"].split("_")[0]].append(r["cer"])
    dialects      = sorted(dialect_data.keys())
    dialect_means = [np.mean(dialect_data[d]) for d in dialects]
    dialect_ns    = [len(dialect_data[d])     for d in dialects]
    DIALECT_NAMES = {
        "DR1": "New England", "DR2": "Northern",   "DR3": "N. Midland",
        "DR4": "S. Midland",  "DR5": "Southern",   "DR6": "New York",
        "DR7": "Western",     "DR8": "Army Brat",
    }

    saved = []

    # ── 1. CER Histogram ──────────────────────────────────────────────────────
    path = _stem(base_path, "01_cer_hist")
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, cers.max() + 0.02, 36)
    ax.hist(cers, bins=bins, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(cers.mean(),    color="#DC2626", lw=1.8, ls="--",
               label=f"Mean = {cers.mean()*100:.1f}%")
    ax.axvline(np.median(cers), color=ORANGE,  lw=1.5, ls=":",
               label=f"Median = {np.median(cers)*100:.1f}%")
    ax.set_title("CER Distribution")
    ax.set_xlabel("Character Error Rate")
    ax.set_ylabel("Utterance Count")
    ax.xaxis.set_major_formatter(pct_fmt)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.annotate(f"n = {len(cers):,}", xy=(0.97, 0.93), xycoords="axes fraction",
                ha="right", fontsize=9, color=GREY)
    fig.suptitle("Pipeline 1 — Normal Hearing Baseline", fontsize=11,
                 color="#6B7280", y=1.01)
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 2. WER Histogram ──────────────────────────────────────────────────────
    path = _stem(base_path, "02_wer_hist")
    fig, ax = plt.subplots(figsize=(8, 5))
    wbins = np.linspace(0, min(wers.max() + 0.05, 2.05), 36)
    ax.hist(wers, bins=wbins, color=ORANGE, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(wers.mean(),    color="#DC2626", lw=1.8, ls="--",
               label=f"Mean = {wers.mean()*100:.1f}%")
    ax.axvline(np.median(wers), color=BLUE,    lw=1.5, ls=":",
               label=f"Median = {np.median(wers)*100:.1f}%")
    ax.set_title("WER Distribution")
    ax.set_xlabel("Word Error Rate")
    ax.set_ylabel("Utterance Count")
    ax.xaxis.set_major_formatter(pct_fmt)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.annotate("WER > 100%\n= insertions", xy=(0.97, 0.72),
                xycoords="axes fraction", ha="right",
                fontsize=8.5, color=GREY, style="italic")
    fig.suptitle("Pipeline 1 — Normal Hearing Baseline", fontsize=11,
                 color="#6B7280", y=1.01)
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 3. Summary Bar ────────────────────────────────────────────────────────
    path = _stem(base_path, "03_summary_bar")
    fig, ax = plt.subplots(figsize=(7, 5))
    m_labels = ["CER", "WER", "Sent. Acc."]
    m_values = [final_cer * 100, final_wer * 100, sent_acc * 100]
    m_colors = [BLUE, ORANGE, GREEN]
    bars = ax.bar(m_labels, m_values, color=m_colors, width=0.5,
                  edgecolor="white", linewidth=0.5, zorder=3)
    for bar, val, c in zip(bars, m_values, m_colors):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{val:.1f}%", ha="center", va="bottom",
                fontsize=13, fontweight="bold", color=c)
    ax.set_title("Aggregate Metrics")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 82)
    ax.yaxis.set_major_formatter(pct_fmtd)
    ax.tick_params(axis="x", labelsize=11)
    ax.axhline(30, color=GREY, lw=0.9, ls="--", alpha=0.6, zorder=2)
    ax.annotate("Typical no-LM CTC ceiling", xy=(2.48, 30.5),
                fontsize=8, color=GREY, va="bottom", ha="right")
    fig.suptitle("Pipeline 1 — Normal Hearing Baseline", fontsize=11,
                 color="#6B7280", y=1.01)
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 4. CER by Utterance Type ──────────────────────────────────────────────
    path = _stem(base_path, "04_utterance_type")
    fig, ax = plt.subplots(figsize=(7, 5))
    ut_labels = ["SA\n(Dialect)", "SI\n(Speaker-Ind.)", "SX\n(Speaker-Sp.)"]
    ut_masks  = [sa_mask, si_mask, sx_mask]
    ut_means  = [cers[m].mean() if m.any() else 0.0 for m in ut_masks]
    ut_stds   = [cers[m].std()  if m.any() else 0.0 for m in ut_masks]
    ut_ns     = [int(m.sum())                        for m in ut_masks]
    ut_colors = ["#22C55E", BLUE, PURPLE]
    ut_bars = ax.bar(ut_labels, [v * 100 for v in ut_means],
                     color=ut_colors, width=0.5, edgecolor="white", zorder=3,
                     yerr=[s * 100 for s in ut_stds], capsize=5,
                     error_kw={"elinewidth": 1.4, "ecolor": "#374151"})
    for bar, mean, n in zip(ut_bars, ut_means, ut_ns):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(bar.get_height() * 0.04, 0.5) + 0.8,
                f"{mean*100:.1f}%\n(n={n})",
                ha="center", va="bottom", fontsize=9.5, color="#111827")
    ax.set_title("CER by Utterance Type")
    ax.set_ylabel("Mean CER (%)")
    ax.set_ylim(0, 45)
    ax.yaxis.set_major_formatter(pct_fmtd)
    ax.annotate("SA sentences seen from\nevery speaker in training",
                xy=(0, 1.5), fontsize=8.5, color=GREY, style="italic", ha="center")
    fig.suptitle("Pipeline 1 — Normal Hearing Baseline", fontsize=11,
                 color="#6B7280", y=1.01)
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 5. CER by Dialect Region ──────────────────────────────────────────────
    path = _stem(base_path, "05_dialect")
    fig, ax = plt.subplots(figsize=(10, 5))
    dial_palette = plt.cm.Blues(np.linspace(0.45, 0.85, len(dialects)))
    dial_x       = np.arange(len(dialects))
    dial_xlabels = [f"{d}\n{DIALECT_NAMES.get(d, '')}" for d in dialects]
    dbars = ax.bar(dial_x, [v * 100 for v in dialect_means],
                   color=dial_palette, edgecolor="white", width=0.6, zorder=3)
    ax.axhline(final_cer * 100, color="#DC2626", lw=1.5, ls="--",
               label=f"Overall mean {final_cer*100:.1f}%", zorder=4)
    for bar, val, n in zip(dbars, dialect_means, dialect_ns):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{val*100:.1f}%\n(n={n})",
                ha="center", va="bottom", fontsize=9, color="#1F2937")
    ax.set_title("Mean CER by Dialect Region")
    ax.set_ylabel("Mean CER (%)")
    ax.set_ylim(0, 38)
    ax.yaxis.set_major_formatter(pct_fmtd)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.set_xticks(dial_x)
    ax.set_xticklabels(dial_xlabels, fontsize=9.5)
    fig.suptitle("Pipeline 1 — Normal Hearing Baseline", fontsize=11,
                 color="#6B7280", y=1.01)
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 6. CER vs WER Scatter ─────────────────────────────────────────────────
    path = _stem(base_path, "06_cer_vs_wer")
    fig, ax = plt.subplots(figsize=(7, 6))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(cers), size=min(600, len(cers)), replace=False)
    ax.scatter(cers[idx] * 100, wers[idx] * 100,
               c=exacts[idx], cmap="RdYlGn",
               alpha=0.55, s=18, linewidths=0, vmin=0, vmax=1)
    m_fit, b_fit = np.polyfit(cers[idx] * 100, wers[idx] * 100, 1)
    xfit = np.linspace(0, cers.max() * 100, 100)
    ax.plot(xfit, m_fit * xfit + b_fit, color="#4B5563", lw=1.4,
            ls="--", alpha=0.75, label=f"Fit: y = {m_fit:.1f}x + {b_fit:.1f}")
    correct_p = mpatches.Patch(color="#22C55E", label="Exact match")
    wrong_p   = mpatches.Patch(color="#EF4444", label="Not exact")
    ax.legend(handles=[correct_p, wrong_p,
                       plt.Line2D([0],[0], color="#4B5563", ls="--", lw=1.4,
                                  label=f"Fit: y = {m_fit:.1f}x + {b_fit:.1f}")],
              fontsize=9.5, framealpha=0.9)
    ax.set_xlabel("CER (%)")
    ax.set_ylabel("WER (%)")
    ax.set_title("CER vs WER  (sample n=600)")
    ax.xaxis.set_major_formatter(pct_fmtd)
    ax.yaxis.set_major_formatter(pct_fmtd)
    fig.suptitle("Pipeline 1 — Normal Hearing Baseline", fontsize=11,
                 color="#6B7280", y=1.01)
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 7. Cumulative CER ─────────────────────────────────────────────────────
    path = _stem(base_path, "07_cumulative_cer")
    fig, ax = plt.subplots(figsize=(8, 5))
    sorted_cers = np.sort(cers)
    cumulative  = np.arange(1, len(sorted_cers) + 1) / len(sorted_cers) * 100
    ax.plot(sorted_cers * 100, cumulative, color=BLUE, lw=2.2, zorder=3)
    ax.fill_between(sorted_cers * 100, cumulative, alpha=0.12, color=BLUE)
    for pct, label in [(25, "Q1"), (50, "Q2"), (75, "Q3")]:
        val = np.percentile(cers, pct) * 100
        ax.axvline(val, color=GREY, lw=1.0, ls=":", alpha=0.8)
        ax.text(val + 0.4, pct - 7, f"{label}\n{val:.1f}%",
                fontsize=8.5, color="#374151", va="top")
    ax.set_xlabel("CER (%)")
    ax.set_ylabel("Cumulative Utterances (%)")
    ax.set_title("Cumulative CER Distribution")
    ax.xaxis.set_major_formatter(pct_fmtd)
    ax.yaxis.set_major_formatter(pct_fmtd)
    ax.set_xlim(0, cers.max() * 100 + 1)
    ax.set_ylim(0, 102)
    fig.suptitle("Pipeline 1 — Normal Hearing Baseline", fontsize=11,
                 color="#6B7280", y=1.01)
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 8. Performance Tier Pie ───────────────────────────────────────────────
    path = _stem(base_path, "08_tier_pie")
    fig, ax = plt.subplots(figsize=(7, 6))
    perfect  = int((cers == 0).sum())
    good     = int(((cers > 0)   & (cers <= 0.2)).sum())
    moderate = int(((cers > 0.2) & (cers <= 0.4)).sum())
    poor     = int((cers > 0.4).sum())
    tier_sizes  = [perfect, good, moderate, poor]
    tier_labels = [f"Perfect (CER=0%)\n{perfect} utts",
                   f"Good (0–20%)\n{good} utts",
                   f"Moderate (20–40%)\n{moderate} utts",
                   f"Poor (>40%)\n{poor} utts"]
    tier_colors = ["#22C55E", "#86EFAC", "#FCA5A5", "#EF4444"]
    wedges, texts, autotexts = ax.pie(
        tier_sizes, labels=tier_labels, colors=tier_colors,
        autopct="%1.1f%%", startangle=140,
        explode=(0.04, 0.02, 0.02, 0.04),
        pctdistance=0.72, labeldistance=1.2,
        textprops={"fontsize": 9.5},
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for at in autotexts:
        at.set_fontsize(9); at.set_fontweight("bold"); at.set_color("#1F2937")
    ax.set_title("Performance Tiers by CER", pad=14)
    fig.suptitle("Pipeline 1 — Normal Hearing Baseline", fontsize=11,
                 color="#6B7280", y=1.01)
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    return saved


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Pipeline 1 - Test Evaluation")
    print("=" * 60)
    print(f"  Device     : {DEVICE}")
    print(f"  NPZ dir    : {NPZ_DIR}")
    print(f"  Checkpoint : {CHECKPOINT}")
    print()

    # ── Collect test files ────────────────────────────────────────────────────
    paths = sorted(str(p) for p in Path(NPZ_DIR).rglob("*.npz"))
    if not paths:
        sys.exit(f"[ERROR] No .npz files found in: {NPZ_DIR}")
    print(f"  Found {len(paths)} test utterances")

    chars    = char_vocab()
    # Training used vocab_size=len(chars)=29, so fc output = 29+1 = 30 (blank at 0)
    # Verify: checkpoint fc.weight shape [30, 768] -> vocab_size=29 ✓
    VOCAB_SIZE = len(chars)   # 29 chars -> model fc = 30 outputs (29 + 1 blank)
    blank_id   = 0            # CTC blank = index 0 (matches training)

    # ── Load checkpoint and auto-detect model parameters ──────────────────────
    if not os.path.exists(CHECKPOINT):
        # Try SWA model as fallback
        alt = CHECKPOINT.replace("asr_ctc_best.pt", "asr_ctc_swa.pt")
        if os.path.exists(alt):
            print(f"  [INFO] Best checkpoint not found, loading SWA: {alt}")
            CHECKPOINT_LOAD = alt
        else:
            sys.exit(f"[ERROR] No checkpoint found at {CHECKPOINT} or {alt}")
    else:
        CHECKPOINT_LOAD = CHECKPOINT

    state = torch.load(CHECKPOINT_LOAD, map_location=DEVICE, weights_only=True)
    # Handle AveragedModel wrapper if needed
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}

    # Auto-detect parameters from checkpoint
    ckpt_vocab = state["fc.weight"].shape[0] - 1   # fc output = vocab+1 (blank at 0)
    VOCAB_SIZE = ckpt_vocab
    blank_id   = 0            # CTC blank = index 0 (matches training)

    # Auto-detect input channels (cnn.0.weight shape is [out_ch, in_ch, k_h, k_w])
    in_channels = state["cnn.0.weight"].shape[1] if "cnn.0.weight" in state else 1
    print(f"  [INFO] Detected checkpoint params: vocab_size={VOCAB_SIZE}, in_channels={in_channels}")

    dataset = TIMITTestDataset(paths, chars, in_channels=in_channels)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                          collate_fn=collate_fn, num_workers=0)

    # ── Instantiate model ─────────────────────────────────────────────────────
    model = CNNBiLSTMCTC(
        n_mels=N_MELS,
        vocab_size=VOCAB_SIZE,
        cnn_channels=CNN_CHANNELS,
        lstm_hidden=LSTM_HIDDEN,
        lstm_layers=LSTM_LAYERS,
        dropout=DROPOUT,
        in_channels=in_channels,
    ).to(DEVICE)

    model.load_state_dict(state)
    model.eval()
    print(f"  Loaded weights from: {CHECKPOINT_LOAD}  (vocab_size={VOCAB_SIZE})")
    print()

    # ── Inference loop ────────────────────────────────────────────────────────
    all_results = []
    total_cer_edits = 0; total_cer_chars = 0
    total_wer_edits = 0; total_wer_words = 0
    exact_match     = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", unit="batch"):
            mels, labels, mel_lens, label_lens, sentences, uids = batch
            mels = mels.to(DEVICE)

            logits   = model(mels)           # (B, T, V+1)
            decoded  = greedy_decode_batch(logits, lengths=mel_lens, blank_id=blank_id)

            for i, (pred_ids, ref_text, uid) in enumerate(zip(decoded, sentences, uids)):
                pred_text = ids_to_text(pred_ids, chars)

                cer_e, cer_n = compute_cer_str(pred_text, ref_text)
                wer_e, wer_n = compute_wer(pred_text, ref_text)

                total_cer_edits += cer_e;  total_cer_chars += cer_n
                total_wer_edits += wer_e;  total_wer_words += wer_n
                if pred_text.strip() == ref_text.strip():
                    exact_match += 1

                all_results.append({
                    "uid":       uid,
                    "reference": ref_text,
                    "predicted": pred_text,
                    "cer":       round(cer_e / cer_n, 4),
                    "wer":       round(wer_e / wer_n, 4),
                    "exact":     int(pred_text.strip() == ref_text.strip()),
                })

    n = len(all_results)
    final_cer  = total_cer_edits / max(total_cer_chars, 1)
    final_wer  = total_wer_edits / max(total_wer_words, 1)
    sent_acc   = exact_match / max(n, 1)

    # ── Print summary ─────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  EVALUATION RESULTS - Pipeline 1 (Normal Hearing)")
    print("=" * 60)
    print(f"  Utterances evaluated : {n}")
    print(f"  CER  (lower = better)      : {final_cer * 100:.2f}%")
    print(f"  WER  (lower = better)      : {final_wer * 100:.2f}%")
    print(f"  Sentence Accuracy    : {sent_acc * 100:.2f}%")
    print(f"  Exact matches        : {exact_match}/{n}")
    print("=" * 60)

    # ── Sample predictions ────────────────────────────────────────────────────
    print("\n  Sample Predictions (first 5):")
    for r in all_results[:5]:
        print(f"  [{r['uid']}]")
        print(f"    REF : {r['reference']}")
        print(f"    HYP : {r['predicted']}")
        print(f"    CER : {r['cer']*100:.1f}%  WER : {r['wer']*100:.1f}%")
        print()

    # ── Save CSV ──────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["uid", "reference", "predicted", "cer", "wer", "exact"])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"  Per-sample results -> {RESULTS_CSV}")

    # ── Save all plots as separate files ─────────────────────────────────────
    saved = save_metrics_plots(all_results, final_cer, final_wer, sent_acc, METRICS_PNG)
    for p in saved:
        print(f"  Plot saved         -> {p}")
    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()