# -*- coding: utf-8 -*-
"""
test_p2.py  —  Pipeline 2 Evaluation Script (CI Baseline)
==========================================================
Runs the FROZEN Pipeline 1 listener model on CI-encoded (electrodogram)
test features and reports:
  • CER  (Character Error Rate)
  • WER  (Word Error Rate)
  • Sentence Accuracy (exact-match at utterance level)
  • ΔCER / ΔWER vs Pipeline 1 baseline  (intelligibility loss from CI encoding)
  • Per-sample predictions saved to results_p2.csv
  • 8 individual metric plots + 1 P1 vs P2 comparison plot

KEY DIFFERENCE FROM test_p1.py
--------------------------------
P3 electrodograms have shape (16, T)  —  16 CI channels × T frames.
The frozen listener expects (T, 80).
We transpose -> (T, 16) then linearly interpolate the frequency axis
16 -> 80 using numpy so the same frozen model weights can be reused
without any retraining.

Usage:
    python test_p2.py

Edit the PATHS section below if your layout differs.
"""

import os
import sys
import csv
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
NPZ_DIR      = "processed-p3/timit/test"      # P2 test split npz folder
CHECKPOINT   = "checkpoints/asr_ctc_best.pt"  # FROZEN P1 listener — not retrained
RESULTS_CSV  = "results/p3/results_p3.csv"
METRICS_PNG  = "results/p3/test_p3_metrics.png"

# Path to P1 results CSV for delta comparison (optional — skipped if not found)
P1_RESULTS_CSV = "results/p1/results_p1.csv"

# ─────────────────────────────────────────────────────────────────────────────
# MODEL HYPER-PARAMS  — must match P1 training exactly (model is FROZEN)
# ─────────────────────────────────────────────────────────────────────────────
N_MELS       = 80          # model input width — electrodogram interpolated to this
CI_CHANNELS  = 16          # actual channels in P3 electrodogram
CNN_CHANNELS = (32, 64, 128)
LSTM_HIDDEN  = 384
LSTM_LAYERS  = 3
DROPOUT      = 0.0
BATCH_SIZE   = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────────────────
# VOCABULARY  (identical to P1)
# ─────────────────────────────────────────────────────────────────────────────
def char_vocab():
    return list("abcdefghijklmnopqrstuvwxyz '")

ALLOWED_CHARS = set(char_vocab())

def normalize_text(text: str) -> str:
    """Lowercase, keep allowed chars, replace apostrophe -> space."""
    lowered  = text.lower()
    filtered = "".join(c for c in lowered if c in ALLOWED_CHARS)
    return " ".join(filtered.replace("'", " ").split())

def ids_to_text(ids, chars):
    """CTC token ids -> string, collapsing apostrophe word separators."""
    raw     = "".join(chars[i - 1] for i in ids if 1 <= i <= len(chars))
    cleaned = raw.replace("'", " ")
    return " ".join(cleaned.split())

# ─────────────────────────────────────────────────────────────────────────────
# ELECTRODOGRAM -> MODEL INPUT UPSAMPLER
# ─────────────────────────────────────────────────────────────────────────────
def upsample_electrodogram(electrodogram: np.ndarray,
                            target_channels: int = 80) -> np.ndarray:
    """
    Upsample a CI electrodogram from (CI_CHANNELS, T) to (T, target_channels)
    so it can be fed into the frozen P1 listener model.

    Method: linear interpolation along the frequency axis using
    torch.nn.functional.interpolate (bilinear on the (1,C,T) pseudo-image).

    This is the standard approach for feeding CI representations into models
    trained on full-resolution spectrograms — the model sees a 'stretched'
    version of the 16-channel electrodogram mapped onto 80 frequency bins.

    Parameters
    ----------
    electrodogram : np.ndarray, shape (CI_CHANNELS, T)
    target_channels : int
        Number of frequency bins expected by the model (default 80).

    Returns
    -------
    upsampled : np.ndarray, shape (T, target_channels)
    """
    # electrodogram: (C, T)  ->  treat as (1, C, T) for interpolation
    x = torch.tensor(electrodogram, dtype=torch.float32).unsqueeze(0)  # (1, C, T)
    # interpolate along dim-1 (frequency) keeping T unchanged
    x = F.interpolate(x.unsqueeze(0),                # (1, 1, C, T)
                      size=(target_channels, x.shape[-1]),
                      mode="bilinear",
                      align_corners=False)
    x = x.squeeze(0).squeeze(0)                       # (target_channels, T)
    return x.permute(1, 0).numpy()                    # (T, target_channels)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL  (exact replica of P1 training definition — weights loaded frozen)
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
# DATASET  (loads electrodogram, upsamples 16->80)
# ─────────────────────────────────────────────────────────────────────────────
class TIMITCIDataset(Dataset):
    """
    Loads P2 .npz files (key: 'electrodogram', shape (16, T)).
    Upsamples frequency axis 16 -> 80 to match frozen P1 listener input.
    """
    def __init__(self, paths, chars, target_channels=80, in_channels=1):
        self.paths           = paths
        self.char2id         = {c: i + 1 for i, c in enumerate(chars)}
        self.target_channels = target_channels
        self.in_channels     = in_channels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        data          = np.load(self.paths[idx], allow_pickle=True)
        electrodogram = data["electrodogram"].astype(np.float32)  # (CI_CHANNELS, T)
        raw           = str(data["transcript"])

        if self.in_channels == 2:
            p1_path = Path(self.paths[idx]).as_posix().replace("processed-p3", "processed-p1")
            if os.path.exists(p1_path):
                p1_data = np.load(p1_path, allow_pickle=True)
                log_mel = p1_data["log_mel"].astype(np.float32)
            else:
                log_mel = data["log_mel"].astype(np.float32) if "log_mel" in data else electrodogram
            
            if electrodogram.shape[0] == self.target_channels:
                feat_elec = electrodogram.T
            else:
                feat_elec = upsample_electrodogram(electrodogram, self.target_channels) # (T, 80)
            
            if log_mel.shape[0] == self.target_channels:
                feat_mel = log_mel.T
            else:
                feat_mel  = upsample_electrodogram(log_mel, self.target_channels)       # (T, 80)
            t_len     = min(feat_elec.shape[0], feat_mel.shape[0])
            feat_elec = feat_elec[:t_len, :]
            feat_mel  = feat_mel[:t_len, :]
            features  = np.stack([feat_mel, feat_elec], axis=1) # (T, 2, 80)
        else:
            if electrodogram.shape[0] == self.target_channels:
                features = electrodogram.T
            else:
                features = upsample_electrodogram(electrodogram, self.target_channels) # (T, 80)

        tokens   = raw.strip().split()
        sentence = normalize_text(" ".join(tokens[2:]) if len(tokens) > 2 else raw)
        label    = [self.char2id[c] for c in sentence if c in self.char2id]
        uid      = Path(self.paths[idx]).stem

        return (torch.tensor(features, dtype=torch.float32),
                torch.tensor(label,    dtype=torch.long),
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
# LEVENSHTEIN / CER / WER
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

def compute_wer(pred_text, ref_text):
    return levenshtein(pred_text.split(), ref_text.split()), max(len(ref_text.split()), 1)

def compute_cer_str(pred_text, ref_text):
    return levenshtein(list(pred_text), list(ref_text)), max(len(ref_text), 1)

# ─────────────────────────────────────────────────────────────────────────────
# STYLE HELPERS  (shared across all plots)
# ─────────────────────────────────────────────────────────────────────────────
BLUE   = "#2563EB"; ORANGE = "#EA580C"; GREEN  = "#16A34A"
PURPLE = "#7C3AED"; GREY   = "#6B7280"; RED    = "#DC2626"
TEAL   = "#0891B2"

pct_fmt  = FuncFormatter(lambda x, _: f"{x*100:.0f}%")
pct_fmtd = FuncFormatter(lambda x, _: f"{x:.0f}%")

def _base_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.facecolor": "#FAFAFA", "figure.facecolor": "white",
        "axes.edgecolor": "#D1D5DB", "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": "#E5E7EB",
        "grid.linewidth": 0.6, "grid.alpha": 1.0,
        "axes.axisbelow": True,
        "xtick.color": "#374151", "ytick.color": "#374151",
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.labelsize": 11, "axes.labelcolor": "#1F2937",
        "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlecolor": "#111827",
    })

def _save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.show()
    plt.close(fig)

def _stem(base_path, suffix):
    p = base_path.rsplit(".", 1)
    return f"{p[0]}_{suffix}.png" if len(p) == 2 else f"{base_path}_{suffix}.png"

def _subtitle(fig, text):
    fig.suptitle(text, fontsize=11, color="#6B7280", y=1.01)

# ─────────────────────────────────────────────────────────────────────────────
# INDIVIDUAL PLOTS
# ─────────────────────────────────────────────────────────────────────────────
def save_metrics_plots(all_results, final_cer, final_wer, sent_acc,
                        base_path, p1_results=None):
    """
    Save 8 per-pipeline plots + 1 P1 vs P2 comparison plot.
    Returns list of saved file paths.
    """
    _base_style()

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
    bins = np.linspace(0, min(cers.max() + 0.02, 1.02), 36)
    ax.hist(cers, bins=bins, color=TEAL, alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.axvline(cers.mean(),     color=RED,    lw=1.8, ls="--",
               label=f"Mean = {cers.mean()*100:.1f}%")
    ax.axvline(np.median(cers), color=ORANGE, lw=1.5, ls=":",
               label=f"Median = {np.median(cers)*100:.1f}%")
    ax.set_title("CER Distribution  (CI Optimised)")
    ax.set_xlabel("Character Error Rate")
    ax.set_ylabel("Utterance Count")
    ax.xaxis.set_major_formatter(pct_fmt)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.annotate(f"n = {len(cers):,}", xy=(0.97, 0.93),
                xycoords="axes fraction", ha="right", fontsize=9, color=GREY)
    _subtitle(fig, "Pipeline 3 — CI Optimised  (16-ch Electrodogram -> Frozen P1 Listener)")
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 2. WER Histogram ──────────────────────────────────────────────────────
    path = _stem(base_path, "02_wer_hist")
    fig, ax = plt.subplots(figsize=(8, 5))
    wbins = np.linspace(0, min(wers.max() + 0.05, 2.05), 36)
    ax.hist(wers, bins=wbins, color=ORANGE, alpha=0.85,
            edgecolor="white", linewidth=0.4)
    ax.axvline(wers.mean(),     color=RED,  lw=1.8, ls="--",
               label=f"Mean = {wers.mean()*100:.1f}%")
    ax.axvline(np.median(wers), color=TEAL, lw=1.5, ls=":",
               label=f"Median = {np.median(wers)*100:.1f}%")
    ax.set_title("WER Distribution  (CI Optimised)")
    ax.set_xlabel("Word Error Rate")
    ax.set_ylabel("Utterance Count")
    ax.xaxis.set_major_formatter(pct_fmt)
    ax.legend(fontsize=10, framealpha=0.9)
    _subtitle(fig, "Pipeline 3 — CI Optimised  (16-ch Electrodogram -> Frozen P1 Listener)")
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 3. Summary Bar ────────────────────────────────────────────────────────
    path = _stem(base_path, "03_summary_bar")
    fig, ax = plt.subplots(figsize=(7, 5))
    m_labels = ["CER", "WER", "Sent. Acc."]
    m_values = [final_cer * 100, final_wer * 100, sent_acc * 100]
    m_colors = [TEAL, ORANGE, GREEN]
    bars = ax.bar(m_labels, m_values, color=m_colors, width=0.5,
                  edgecolor="white", linewidth=0.5, zorder=3)
    for bar, val, c in zip(bars, m_values, m_colors):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{val:.1f}%", ha="center", va="bottom",
                fontsize=13, fontweight="bold", color=c)
    ax.set_title("Aggregate Metrics  (CI Optimised)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_formatter(pct_fmtd)
    ax.axhline(30, color=GREY, lw=0.9, ls="--", alpha=0.6, zorder=2)
    ax.annotate("P1 no-LM ceiling ~30%", xy=(2.48, 30.5),
                fontsize=8, color=GREY, va="bottom", ha="right")
    _subtitle(fig, "Pipeline 3 — CI Optimised  (16-ch Electrodogram -> Frozen P1 Listener)")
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
    ut_colors = ["#22C55E", TEAL, PURPLE]
    ut_bars = ax.bar(ut_labels, [v * 100 for v in ut_means],
                     color=ut_colors, width=0.5, edgecolor="white", zorder=3,
                     yerr=[s * 100 for s in ut_stds], capsize=5,
                     error_kw={"elinewidth": 1.4, "ecolor": "#374151"})
    for bar, mean, n in zip(ut_bars, ut_means, ut_ns):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(bar.get_height() * 0.04, 0.5) + 0.8,
                f"{mean*100:.1f}%\n(n={n})",
                ha="center", va="bottom", fontsize=9.5, color="#111827")
    ax.set_title("CER by Utterance Type  (CI Optimised)")
    ax.set_ylabel("Mean CER (%)")
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_formatter(pct_fmtd)
    _subtitle(fig, "Pipeline 3 — CI Optimised")
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 5. CER by Dialect ─────────────────────────────────────────────────────
    path = _stem(base_path, "05_dialect")
    fig, ax = plt.subplots(figsize=(10, 5))
    dial_palette = plt.cm.GnBu(np.linspace(0.45, 0.85, len(dialects)))
    dial_x       = np.arange(len(dialects))
    dial_xlabels = [f"{d}\n{DIALECT_NAMES.get(d, '')}" for d in dialects]
    dbars = ax.bar(dial_x, [v * 100 for v in dialect_means],
                   color=dial_palette, edgecolor="white", width=0.6, zorder=3)
    ax.axhline(final_cer * 100, color=RED, lw=1.5, ls="--",
               label=f"Overall mean {final_cer*100:.1f}%", zorder=4)
    for bar, val, n in zip(dbars, dialect_means, dialect_ns):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{val*100:.1f}%\n(n={n})",
                ha="center", va="bottom", fontsize=9, color="#1F2937")
    ax.set_title("Mean CER by Dialect Region  (CI Optimised)")
    ax.set_ylabel("Mean CER (%)")
    ax.set_ylim(0, max([v * 100 for v in dialect_means]) * 1.35 + 5)
    ax.yaxis.set_major_formatter(pct_fmtd)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.set_xticks(dial_x)
    ax.set_xticklabels(dial_xlabels, fontsize=9.5)
    _subtitle(fig, "Pipeline 3 — CI Optimised")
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
            ls="--", alpha=0.75)
    correct_p = mpatches.Patch(color="#22C55E", label="Exact match")
    wrong_p   = mpatches.Patch(color="#EF4444", label="Not exact")
    ax.legend(handles=[correct_p, wrong_p,
                       plt.Line2D([0], [0], color="#4B5563", ls="--", lw=1.4,
                                  label=f"Fit: y = {m_fit:.1f}x + {b_fit:.1f}")],
              fontsize=9.5, framealpha=0.9)
    ax.set_xlabel("CER (%)")
    ax.set_ylabel("WER (%)")
    ax.set_title("CER vs WER  (CI Optimised, sample n=600)")
    ax.xaxis.set_major_formatter(pct_fmtd)
    ax.yaxis.set_major_formatter(pct_fmtd)
    _subtitle(fig, "Pipeline 3 — CI Optimised")
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 7. Cumulative CER ─────────────────────────────────────────────────────
    path = _stem(base_path, "07_cumulative_cer")
    fig, ax = plt.subplots(figsize=(8, 5))
    sorted_cers = np.sort(cers)
    cumulative  = np.arange(1, len(sorted_cers) + 1) / len(sorted_cers) * 100
    ax.plot(sorted_cers * 100, cumulative, color=TEAL, lw=2.2, zorder=3,
            label="Pipeline 3 (Optimised CI)")
    ax.fill_between(sorted_cers * 100, cumulative, alpha=0.12, color=TEAL)
    # Overlay P1 curve if data available
    if p1_results is not None:
        p1_cers_sorted = np.sort([r["cer"] for r in p1_results])
        p1_cum = np.arange(1, len(p1_cers_sorted) + 1) / len(p1_cers_sorted) * 100
        ax.plot(p1_cers_sorted * 100, p1_cum, color=BLUE, lw=1.8,
                ls="--", alpha=0.7, label="Pipeline 1 (Normal)")
    for pct, label in [(25, "Q1"), (50, "Q2"), (75, "Q3")]:
        val = np.percentile(cers, pct) * 100
        ax.axvline(val, color=GREY, lw=1.0, ls=":", alpha=0.8)
        ax.text(val + 0.4, pct - 7, f"{label}\n{val:.1f}%",
                fontsize=8.5, color="#374151", va="top")
    ax.set_xlabel("CER (%)")
    ax.set_ylabel("Cumulative Utterances (%)")
    ax.set_title("Cumulative CER Distribution  (CI Optimised)")
    ax.xaxis.set_major_formatter(pct_fmtd)
    ax.yaxis.set_major_formatter(pct_fmtd)
    ax.set_xlim(0, max(cers.max() * 100 + 1, 80))
    ax.set_ylim(0, 102)
    ax.legend(fontsize=10, framealpha=0.9)
    _subtitle(fig, "Pipeline 3 — CI Optimised")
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
    ax.set_title("Performance Tiers by CER  (CI Optimised)", pad=14)
    _subtitle(fig, "Pipeline 3 — CI Optimised")
    fig.tight_layout()
    _save(fig, path); saved.append(path)

    # ── 9. Information Loss — P1 -> P2 (6-panel focused drop analysis) ────────
    if p1_results is not None:
        path = _stem(base_path, "09_information_loss")

        p1_cers   = np.array([r["cer"]   for r in p1_results])
        p1_wers   = np.array([r["wer"]   for r in p1_results])
        p1_exacts = np.array([r["exact"] for r in p1_results])

        # Align by uid — per-utterance matched deltas
        p1_uid_map = {r["uid"]: r for r in p1_results}
        matched_p1_cer, matched_p3_cer = [], []
        matched_p1_wer, matched_p3_wer = [], []
        for r in all_results:
            if r["uid"] in p1_uid_map:
                matched_p1_cer.append(p1_uid_map[r["uid"]]["cer"])
                matched_p3_cer.append(r["cer"])
                matched_p1_wer.append(p1_uid_map[r["uid"]]["wer"])
                matched_p3_wer.append(r["wer"])
        matched_p1_cer = np.array(matched_p1_cer)
        matched_p3_cer = np.array(matched_p3_cer)
        matched_p1_wer = np.array(matched_p1_wer)
        matched_p3_wer = np.array(matched_p3_wer)
        cer_delta = matched_p3_cer - matched_p1_cer   # +ve = degradation
        wer_delta = matched_p3_wer - matched_p1_wer

        d_cer = (final_cer    - p1_cers.mean()) * 100
        d_wer = (final_wer    - p1_wers.mean()) * 100
        d_acc = (sent_acc     - p1_exacts.mean()) * 100

        n_degraded = int((cer_delta >  0.01).sum())
        n_improved = int((cer_delta < -0.01).sum())
        n_same     = len(cer_delta) - n_degraded - n_improved

        # ── Layout: 3 rows x 2 cols ──────────────────────────────────────────
        fig = plt.figure(figsize=(16, 14))
        gs  = fig.add_gridspec(3, 2, hspace=0.52, wspace=0.32,
                               left=0.07, right=0.96, top=0.92, bottom=0.06)
        fig.suptitle(
            "Information Loss: Normal Hearing  ->  Cochlear Implant Encoding\n"
            f"P1 (80 Mel bands, normal hearing)  vs  P3 ({CI_CHANNELS}-electrode electrodogram)",
            fontsize=15, fontweight="bold", color="#111827"
        )

        # ── A: Drop scorecards ───────────────────────────────────────────────
        ax = fig.add_subplot(gs[0, 0])
        ax.axis("off")
        ax.set_title("A — Aggregate Drop  (P2 − P1)", fontsize=12,
                     fontweight="bold", color="#111827", pad=6)
        metrics_drop = [
            ("CER",         p1_cers.mean()*100, final_cer*100,    d_cer, BLUE,  TEAL),
            ("WER",         p1_wers.mean()*100, final_wer*100,    d_wer, BLUE,  TEAL),
            ("Sentence Acc",p1_exacts.mean()*100, sent_acc*100,   d_acc, GREEN, "#0D9488"),
        ]
        row_y = [0.72, 0.40, 0.08]
        for (label, p1v, p2v, drop, c1, c2), y in zip(metrics_drop, row_y):
            ax.add_patch(plt.Rectangle((0.02, y), 0.26, 0.22,
                transform=ax.transAxes, facecolor=c1, alpha=0.15,
                edgecolor=c1, linewidth=1.5))
            ax.text(0.15, y+0.16, "P1", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color=c1, fontweight="bold")
            ax.text(0.15, y+0.07, f"{p1v:.1f}%", transform=ax.transAxes,
                ha="center", va="center", fontsize=15, color=c1, fontweight="bold")
            arrow_col = RED if drop > 0 else GREEN
            ax.annotate("", xy=(0.44, y+0.11), xytext=(0.30, y+0.11),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=arrow_col, lw=2.0))
            ax.text(0.37, y+0.19, f"{drop:+.1f} pp", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=9.5, color=arrow_col, fontweight="bold")
            ax.add_patch(plt.Rectangle((0.46, y), 0.26, 0.22,
                transform=ax.transAxes, facecolor=c2, alpha=0.15,
                edgecolor=c2, linewidth=1.5))
            ax.text(0.59, y+0.16, "P3", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color=c2, fontweight="bold")
            ax.text(0.59, y+0.07, f"{p2v:.1f}%", transform=ax.transAxes,
                ha="center", va="center", fontsize=15, color=c2, fontweight="bold")
            ax.text(0.80, y+0.11, label, transform=ax.transAxes,
                ha="left", va="center", fontsize=11, color="#374151", fontweight="bold")

        # ── B: Per-utterance CER scatter ─────────────────────────────────────
        ax = fig.add_subplot(gs[0, 1])
        diag_max = max(matched_p1_cer.max(), matched_p3_cer.max()) * 100 + 3
        ax.fill_between([0, diag_max], [0, diag_max], [diag_max, diag_max],
                        alpha=0.06, color="#EF4444", zorder=1)
        ax.fill_between([0, diag_max], [0, 0], [0, diag_max],
                        alpha=0.06, color="#22C55E", zorder=1)
        sc = ax.scatter(matched_p1_cer * 100, matched_p3_cer * 100,
                        c=cer_delta * 100, cmap="RdYlGn_r",
                        alpha=0.45, s=11, linewidths=0, vmin=-15, vmax=60, zorder=3)
        ax.plot([0, diag_max], [0, diag_max], color="#6B7280",
                lw=1.4, ls="--", alpha=0.8, zorder=4, label="No change")
        cbar = fig.colorbar(sc, ax=ax, label="ΔCER (pp)", shrink=0.82, pad=0.02)
        cbar.ax.tick_params(labelsize=8)
        ax.set_xlim(0, diag_max); ax.set_ylim(0, diag_max)
        ax.set_xlabel("P1 CER — Normal Hearing (%)", fontsize=10)
        ax.set_ylabel("P3 CER — CI Encoding (%)", fontsize=10)
        ax.set_title("B — Per-Utterance CER  (above diagonal = CI worse)",
                     fontsize=12, fontweight="bold", color="#111827")
        ax.xaxis.set_major_formatter(pct_fmtd)
        ax.yaxis.set_major_formatter(pct_fmtd)
        ax.legend(fontsize=9, framealpha=0.9)
        ax.annotate(
            f"Degraded : {n_degraded/len(cer_delta)*100:.1f}%  ▲\n"
            f"Unchanged: {n_same/len(cer_delta)*100:.1f}%  —\n"
            f"Improved : {n_improved/len(cer_delta)*100:.1f}%  ▼",
            xy=(0.97, 0.04), xycoords="axes fraction",
            ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                      edgecolor="#D1D5DB", alpha=0.95))
        ax.text(diag_max * 0.72, diag_max * 0.15, "CI better",
                fontsize=8.5, color="#15803D", alpha=0.7, fontstyle="italic")
        ax.text(diag_max * 0.08, diag_max * 0.82, "CI worse",
                fontsize=8.5, color="#B91C1C", alpha=0.7, fontstyle="italic")

        # ── C: ΔCER histogram ─────────────────────────────────────────────────
        ax = fig.add_subplot(gs[1, 0])
        delta_pp = cer_delta * 100
        bins = np.linspace(delta_pp.min() - 0.5, min(delta_pp.max() + 0.5, 101), 42)
        neg_m = delta_pp < 0
        pos_m = delta_pp >= 0
        if neg_m.any():
            ax.hist(delta_pp[neg_m], bins=bins, color="#22C55E", alpha=0.82,
                    edgecolor="white", linewidth=0.3, label=f"Improved  (n={neg_m.sum()})")
        if pos_m.any():
            ax.hist(delta_pp[pos_m], bins=bins, color="#EF4444", alpha=0.82,
                    edgecolor="white", linewidth=0.3, label=f"Degraded  (n={pos_m.sum()})")
        ax.axvline(0,               color="#1F2937", lw=1.5, zorder=5)
        ax.axvline(delta_pp.mean(), color=RED,       lw=2.0, ls="--", zorder=5,
                   label=f"Mean ΔCER = {delta_pp.mean():+.1f} pp")
        ax.axvline(np.median(delta_pp), color=ORANGE, lw=1.5, ls=":", zorder=5,
                   label=f"Median    = {np.median(delta_pp):+.1f} pp")
        ax.set_xlabel("ΔCER  =  CER_P2 − CER_P1  (percentage points)", fontsize=10)
        ax.set_ylabel("Utterance Count", fontsize=10)
        ax.set_title("C — Distribution of CER Drop per Utterance\n"
                     "(positive = information lost to CI encoding)",
                     fontsize=12, fontweight="bold", color="#111827")
        ax.xaxis.set_major_formatter(pct_fmtd)
        ax.legend(fontsize=9, framealpha=0.9)
        ax.annotate(
            f"Mean ΔCER   : {delta_pp.mean():+.1f} pp\n"
            f"Median ΔCER : {np.median(delta_pp):+.1f} pp\n"
            f"Std ΔCER    : {delta_pp.std():.1f} pp\n"
            f"Max drop    : {delta_pp.max():+.1f} pp",
            xy=(0.97, 0.96), xycoords="axes fraction",
            ha="right", va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                      edgecolor="#D1D5DB", alpha=0.95))

        # ── D: Cumulative CER overlay — shaded gap IS the loss ───────────────
        ax = fig.add_subplot(gs[1, 1])
        p1s  = np.sort(matched_p1_cer)
        p3s  = np.sort(matched_p3_cer)
        pcts = np.linspace(0, 100, len(p1s))
        ax.plot(p1s * 100, pcts, color=BLUE, lw=2.2, label="P1 — Normal Hearing")
        ax.plot(p3s * 100, pcts, color=TEAL, lw=2.2, label="P3 — CI Optimised")
        ax.fill_betweenx(pcts, p1s * 100, p3s * 100,
                         where=(p3s >= p1s), alpha=0.18, color="#EF4444",
                         label="CI loss region")
        ax.fill_betweenx(pcts, p1s * 100, p3s * 100,
                         where=(p3s < p1s), alpha=0.18, color="#22C55E",
                         label="CI gain region")
        p1_med = np.median(matched_p1_cer) * 100
        p3_med = np.median(matched_p3_cer) * 100
        ax.annotate("", xy=(p3_med, 50), xytext=(p1_med, 50),
                    arrowprops=dict(arrowstyle="<->", color=RED, lw=1.8))
        ax.text((p1_med + p3_med) / 2, 53,
                f"Δ={p3_med - p1_med:+.1f}pp at median",
                ha="center", fontsize=8.5, color=RED, fontweight="bold")
        ax.set_xlabel("CER (%)", fontsize=10)
        ax.set_ylabel("Cumulative Utterances (%)", fontsize=10)
        ax.set_title("D — Cumulative CER: Rightward Shift = Intelligibility Loss",
                     fontsize=12, fontweight="bold", color="#111827")
        ax.xaxis.set_major_formatter(pct_fmtd)
        ax.yaxis.set_major_formatter(pct_fmtd)
        ax.set_xlim(0, max(p3s.max() * 100 + 2, 80))
        ax.set_ylim(0, 102)
        ax.legend(fontsize=9, framealpha=0.9)

        # ── E: Utterance fate pie ─────────────────────────────────────────────
        ax = fig.add_subplot(gs[2, 0])
        both_perfect = int(((matched_p1_cer == 0) & (matched_p3_cer == 0)).sum())
        p1_lost      = int(((matched_p1_cer == 0) & (matched_p3_cer > 0)).sum())
        ci_stable    = int(((matched_p1_cer > 0) & (np.abs(cer_delta) <= 0.05)).sum())
        ci_bad       = int(((matched_p1_cer > 0) & (cer_delta > 0.05)).sum())
        ci_gain      = int((cer_delta < -0.05).sum())
        fate_sizes  = [both_perfect, p1_lost, ci_stable, ci_bad, ci_gain]
        fate_labels = [
            f"Both perfect\n{both_perfect}",
            f"P1 perfect -> CI broken\n{p1_lost}  (critical loss)",
            f"Stable  (|ΔCER| <= 5pp)\n{ci_stable}",
            f"CI significantly worse\n(ΔCER > 5pp)  {ci_bad}",
            f"CI accidentally better\n{ci_gain}",
        ]
        fate_colors  = ["#16A34A", "#B91C1C", "#93C5FD", "#FCA5A5", "#86EFAC"]
        fate_explode = (0.02, 0.10, 0.02, 0.05, 0.02)
        wedges, texts, autotexts = ax.pie(
            fate_sizes, labels=fate_labels, colors=fate_colors,
            autopct="%1.1f%%", startangle=100, explode=fate_explode,
            pctdistance=0.68, labeldistance=1.20,
            textprops={"fontsize": 8.5},
            wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        )
        for at in autotexts:
            at.set_fontsize(8.5); at.set_fontweight("bold"); at.set_color("#1F2937")
        ax.set_title("E — Utterance Fate: What the CI Encoding Costs",
                     fontsize=12, fontweight="bold", color="#111827", pad=12)

        # ── F: Drop by utterance type ─────────────────────────────────────────
        ax = fig.add_subplot(gs[2, 1])

        def utype_local(uid):
            if "_SA" in uid: return "SA"
            if "_SI" in uid: return "SI"
            return "SX"

        type_deltas = {"SA": [], "SI": [], "SX": []}
        for r, d in zip(all_results, cer_delta):
            if r["uid"] in p1_uid_map:
                type_deltas[utype_local(r["uid"])].append(d)

        ut_labels = ["SA\n(Dialect)", "SI\n(Speaker-Ind.)", "SX\n(Speaker-Sp.)"]
        ut_keys   = ["SA", "SI", "SX"]
        ut_means  = [np.mean(type_deltas[k]) * 100 if type_deltas[k] else 0 for k in ut_keys]
        ut_stds   = [np.std(type_deltas[k])  * 100 if type_deltas[k] else 0 for k in ut_keys]
        ut_ns     = [len(type_deltas[k]) for k in ut_keys]
        bar_colors = [RED if v > 0 else GREEN for v in ut_means]
        bars = ax.bar(ut_labels, ut_means, color=bar_colors, width=0.45,
                      edgecolor="white", zorder=3,
                      yerr=ut_stds, capsize=6,
                      error_kw={"elinewidth": 1.5, "ecolor": "#374151"})
        ax.axhline(0, color="#1F2937", lw=1.2, zorder=4)
        ax.axhline(delta_pp.mean(), color=RED, lw=1.4, ls="--", alpha=0.6,
                   label=f"Overall mean ΔCER = {delta_pp.mean():+.1f}pp")
        for bar, val, std, n in zip(bars, ut_means, ut_stds, ut_ns):
            offset = std + 0.5 if val >= 0 else -(std + 2.0)
            ax.text(bar.get_x() + bar.get_width() / 2,
                    val + offset,
                    f"{val:+.1f}pp\n(n={n})",
                    ha="center", va="bottom" if val >= 0 else "top",
                    fontsize=9.5, fontweight="bold", color="#111827")
        ax.set_ylabel("Mean ΔCER (percentage points)", fontsize=10)
        ax.set_title("F — CER Drop by Utterance Type\n"
                     "(positive = more information lost for that type)",
                     fontsize=12, fontweight="bold", color="#111827")
        ax.yaxis.set_major_formatter(pct_fmtd)
        ax.legend(fontsize=9, framealpha=0.9)

        _save(fig, path); saved.append(path)

    return saved


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Pipeline 3 — CI Optimised Evaluation")
    print("=" * 60)
    print(f"  Device     : {DEVICE}")
    print(f"  NPZ dir    : {NPZ_DIR}")
    print(f"  Checkpoint : {CHECKPOINT}  [FROZEN — no retraining]")
    print(f"  CI channels: {CI_CHANNELS} -> upsampled to {N_MELS} for model input")
    print()

    # ── Collect test files ────────────────────────────────────────────────────
    paths = sorted(str(p) for p in Path(NPZ_DIR).rglob("*.npz"))
    if not paths:
        sys.exit(f"[ERROR] No .npz files found in: {NPZ_DIR}")
    print(f"  Found {len(paths)} test utterances")

    chars      = char_vocab()
    VOCAB_SIZE = len(chars)
    blank_id   = 0

    # ── Load checkpoint and auto-detect model parameters ──────────────────────
    if not os.path.exists(CHECKPOINT):
        alt = CHECKPOINT.replace("asr_ctc_best.pt", "asr_ctc_swa.pt")
        if os.path.exists(alt):
            print(f"  [INFO] Best checkpoint not found, loading SWA: {alt}")
            ckpt_path = alt
        else:
            sys.exit(f"[ERROR] No checkpoint found at {CHECKPOINT} or {alt}")
    else:
        ckpt_path = CHECKPOINT

    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}

    # Auto-detect parameters from checkpoint
    ckpt_vocab = state["fc.weight"].shape[0] - 1
    VOCAB_SIZE = ckpt_vocab
    blank_id   = 0

    # Auto-detect input channels (cnn.0.weight shape is [out_ch, in_ch, k_h, k_w])
    in_channels = state["cnn.0.weight"].shape[1] if "cnn.0.weight" in state else 1
    print(f"  [INFO] Detected checkpoint params: vocab_size={VOCAB_SIZE}, in_channels={in_channels}")

    dataset = TIMITCIDataset(paths, chars, target_channels=N_MELS, in_channels=in_channels)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                          collate_fn=collate_fn, num_workers=0)

    # ── Instantiate frozen model ──────────────────────────────────────────────
    model = CNNBiLSTMCTC(
        n_mels=N_MELS, vocab_size=VOCAB_SIZE,
        cnn_channels=CNN_CHANNELS, lstm_hidden=LSTM_HIDDEN,
        lstm_layers=LSTM_LAYERS,  dropout=DROPOUT,
        in_channels=in_channels,
    ).to(DEVICE)

    model.load_state_dict(state)
    model.eval()
    # Freeze all parameters — purely inference, no grad needed
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"  Loaded FROZEN weights: {ckpt_path}  (vocab={VOCAB_SIZE})")
    print()

    # ── Inference loop ────────────────────────────────────────────────────────
    all_results     = []
    total_cer_edits = 0; total_cer_chars = 0
    total_wer_edits = 0; total_wer_words = 0
    exact_match     = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating P3", unit="batch"):
            mels, labels, mel_lens, label_lens, sentences, uids = batch
            mels = mels.to(DEVICE)

            logits  = model(mels)
            decoded = greedy_decode_batch(logits, lengths=mel_lens, blank_id=blank_id)

            for pred_ids, ref_text, uid in zip(decoded, sentences, uids):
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

    n          = len(all_results)
    final_cer  = total_cer_edits / max(total_cer_chars, 1)
    final_wer  = total_wer_edits / max(total_wer_words, 1)
    sent_acc   = exact_match / max(n, 1)

    # -- Print summary ---------------------------------------------------------
    print()
    print("=" * 60)
    print("  EVALUATION RESULTS - Pipeline 3 (CI Optimised)")
    print("=" * 60)
    print(f"  Utterances evaluated : {n}")
    print(f"  CER  (lower = better)      : {final_cer * 100:.2f}%")
    print(f"  WER  (lower = better)      : {final_wer * 100:.2f}%")
    print(f"  Sentence Accuracy    : {sent_acc * 100:.2f}%")
    print(f"  Exact matches        : {exact_match}/{n}")

    # -- Load P1 results for delta reporting -----------------------------------
    p1_results = None
    if os.path.exists(P1_RESULTS_CSV):
        with open(P1_RESULTS_CSV, newline="", encoding="utf-8") as f:
            p1_results = [{"uid": r["uid"], "cer": float(r["cer"]),
                           "wer": float(r["wer"]), "exact": int(r["exact"]),
                           "reference": r["reference"], "predicted": r["predicted"]}
                          for r in csv.DictReader(f)]
        p1_cer = np.mean([r["cer"] for r in p1_results])
        p1_wer = np.mean([r["wer"] for r in p1_results])
        p1_acc = np.mean([r["exact"] for r in p1_results])
        print()
        print("  DELTA vs Pipeline 1 (intelligibility loss from CI encoding)")
        print(f"  dCER  : {final_cer*100:.2f}% - {p1_cer*100:.2f}% = "
              f"{(final_cer - p1_cer)*100:+.2f} pp")
        print(f"  dWER  : {final_wer*100:.2f}% - {p1_wer*100:.2f}% = "
              f"{(final_wer - p1_wer)*100:+.2f} pp")
        print(f"  dAcc  : {sent_acc*100:.2f}% - {p1_acc*100:.2f}% = "
              f"{(sent_acc - p1_acc)*100:+.2f} pp")
    else:
        print(f"\n  [INFO] P1 results not found at {P1_RESULTS_CSV} - skipping delta.")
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
        writer = csv.DictWriter(
            f, fieldnames=["uid", "reference", "predicted", "cer", "wer", "exact"])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"  Per-sample results -> {RESULTS_CSV}")

    # ── Save all plots ────────────────────────────────────────────────────────
    saved = save_metrics_plots(all_results, final_cer, final_wer, sent_acc,
                               METRICS_PNG, p1_results=p1_results)
    for p in saved:
        print(f"  Plot saved         -> {p}")
    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()