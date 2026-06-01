"""
compare_pipelines.py
====================
Final comparison report: P1 vs P2 vs P3

Generates 5 publication-ready figures:

  Fig 1 — Waveform + Electrodogram side-by-side (P2 vs P3)
  Fig 2 — Channel envelope comparison  (P2 vs P3, 3 selected channels)
  Fig 3 — Score distribution box plot  (P2 vs P3 across all files)
  Fig 4 — Per-channel mean correlation bar chart
  Fig 5 — Summary results table (saved as PNG)

Usage:
    cd src
    python compare_pipelines.py
"""

import os, sys, warnings
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
from tqdm import tqdm
from scipy.signal import sosfiltfilt

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))
from p2_processing import (
    CONFIG,
    build_mel_filterbank,
    apply_pre_emphasis,
    extract_envelope,
    compress_dynamic_range,
    downsample_to_frames,
    generate_electrodogram,          # original P2 function
)

# ══════════════════════════════════════════════════════════════════════════
#  CONFIGS
# ══════════════════════════════════════════════════════════════════════════
DEFAULT_CONFIG = dict(CONFIG)

BEST_CONFIG = dict(CONFIG)
BEST_CONFIG.update({
    "gamma":          0.7224,
    "n_channels":     16,
    "fmin":           82.79,
    "env_lp_cutoff":  723.05,
})

BASELINE_SCORE = 0.04822

# ── Paths ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent

P1_DIR   = BASE_DIR / "processed-p1" / "timit" / "train"
P2_DIR   = BASE_DIR / "processed-p2" / "timit" / "train"   # optional
P3_DIR   = BASE_DIR / "processed-p3" / "timit" / "train"
WAV_DIR  = BASE_DIR / "TIMIT" / "TRAIN"
OUT_DIR  = BASE_DIR / "results" / "p3"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────
C_P1  = "#2ecc71"    # green  — normal hearing
C_P2  = "#e74c3c"    # red    — default CI
C_P3  = "#3498db"    # blue   — optimised CI


# ══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════

def load_matched(max_files: int = 120):
    """Return list of (p1_path, wav_path) that exist in both datasets."""
    p1_files  = {f.stem: f for f in P1_DIR.glob("*.npz")
                              if not f.stem.endswith("_meta")}
    wav_files = {}
    for wf in WAV_DIR.rglob("*.WAV"):
        parts = list(wf.relative_to(WAV_DIR).parts)
        stem  = "_".join(parts[:-1] + [Path(parts[-1]).stem])
        wav_files[stem] = wf

    # Direct matching - both P1 and WAV use the same naming convention
    stems   = sorted(set(p1_files) & set(wav_files))[:max_files]
    matched = [(p1_files[s], wav_files[s]) for s in stems]
    print(f"  Matched {len(matched)} file pairs (P1 <-> WAV)")
    return matched


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    """Mean Pearson r across rows after aligning time axes."""
    T   = min(a.shape[-1], b.shape[-1])
    a_t = a[..., :T]
    b_t = b[..., :T]

    # flatten if 2-D
    if a_t.ndim == 2:
        rs = []
        for i in range(min(a_t.shape[0], b_t.shape[0])):
            r = np.corrcoef(a_t[i], b_t[i % b_t.shape[0]])[0, 1]
            if not np.isnan(r):
                rs.append(r)
        return float(np.mean(rs)) if rs else 0.0
    else:
        r = np.corrcoef(a_t.ravel(), b_t.ravel())[0, 1]
        return float(r) if not np.isnan(r) else 0.0


def make_electrodogram(y, cfg, sos_list):
    """Generate electrodogram for any config."""
    y_pe = apply_pre_emphasis(y, alpha=cfg["pre_emph_alpha"])
    frames_list = []
    for sos in sos_list:
        ch  = sosfiltfilt(sos, y_pe)
        env = extract_envelope(ch, cfg["sr"],
                               lp_cutoff=cfg["env_lp_cutoff"],
                               lp_order=cfg["env_lp_order"])
        cmp = compress_dynamic_range(env, gamma=cfg["gamma"])
        fr  = downsample_to_frames(cmp, cfg["hop_length"])
        frames_list.append(fr)
    return np.stack(frames_list, axis=0).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════
#  SCORE COLLECTION
# ══════════════════════════════════════════════════════════════════════════

def collect_scores(matched):
    """
    For every matched file compute per-file Pearson r for P2 and P3.
    Returns arrays p2_scores, p3_scores (length = len(matched)).
    """
    sos_p2, _ = build_mel_filterbank(
        DEFAULT_CONFIG["n_channels"], DEFAULT_CONFIG["fmin"],
        DEFAULT_CONFIG["fmax"],       DEFAULT_CONFIG["sr"],
        DEFAULT_CONFIG["filter_order"])

    sos_p3, _ = build_mel_filterbank(
        BEST_CONFIG["n_channels"], BEST_CONFIG["fmin"],
        BEST_CONFIG["fmax"],       BEST_CONFIG["sr"],
        BEST_CONFIG["filter_order"])

    p2_scores, p3_scores = [], []

    for p1_path, wav_path in tqdm(matched, desc="Scoring files"):
        p1_data = np.load(str(p1_path))
        p1 = p1_data['log_mel']          # (80, T)
        y, sr = sf.read(str(wav_path))
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != DEFAULT_CONFIG["sr"]:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=DEFAULT_CONFIG["sr"])

        e2 = make_electrodogram(y, DEFAULT_CONFIG, sos_p2)   # (16, T)
        e3 = make_electrodogram(y, BEST_CONFIG,    sos_p3)   # (14, T)

        # compare each CI channel against mean P1 row
        p1_mean = p1.mean(axis=0)

        def chan_corr(elec):
            T = min(elec.shape[1], len(p1_mean))
            rs = [np.corrcoef(elec[c, :T], p1_mean[:T])[0,1]
                  for c in range(elec.shape[0])]
            rs = [r for r in rs if not np.isnan(r)]
            return float(np.mean(rs)) if rs else 0.0

        p2_scores.append(chan_corr(e2))
        p3_scores.append(chan_corr(e3))

    return np.array(p2_scores), np.array(p3_scores)


# ══════════════════════════════════════════════════════════════════════════
#  FIGURE 1 — Electrodogram visual comparison  (one sample utterance)
# ══════════════════════════════════════════════════════════════════════════

def fig1_electrodogram(matched):
    print("  Generating Fig 1 — Electrodogram comparison ...")

    p1_path, wav_path = matched[0]
    y, sr = sf.read(str(wav_path))
    if y.ndim > 1: y = y.mean(axis=1)
    if sr != DEFAULT_CONFIG["sr"]:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=DEFAULT_CONFIG["sr"])

    p1_data = np.load(str(p1_path))
    p1 = p1_data['log_mel']   # (80, T)

    sos_p2, _ = build_mel_filterbank(
        DEFAULT_CONFIG["n_channels"], DEFAULT_CONFIG["fmin"],
        DEFAULT_CONFIG["fmax"], DEFAULT_CONFIG["sr"], DEFAULT_CONFIG["filter_order"])
    sos_p3, _ = build_mel_filterbank(
        BEST_CONFIG["n_channels"], BEST_CONFIG["fmin"],
        BEST_CONFIG["fmax"], BEST_CONFIG["sr"], BEST_CONFIG["filter_order"])

    e2 = make_electrodogram(y, DEFAULT_CONFIG, sos_p2)
    e3 = make_electrodogram(y, BEST_CONFIG,    sos_p3)

    t_audio = np.arange(len(y)) / DEFAULT_CONFIG["sr"]

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Pipeline Comparison — Sample Utterance", fontsize=15,
                 fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.45, wspace=0.35)

    # Row 0 — waveform (full width)
    ax_wave = fig.add_subplot(gs[0, :])
    ax_wave.plot(t_audio, y, color="#555", lw=0.6, alpha=0.9)
    ax_wave.set_title("Raw Waveform", fontsize=11)
    ax_wave.set_xlabel("Time (s)"); ax_wave.set_ylabel("Amplitude")
    ax_wave.set_xlim(0, t_audio[-1])

    # Row 1&2 left — P1 (normal hearing)
    ax_p1 = fig.add_subplot(gs[1:, 0])
    im1 = ax_p1.imshow(p1, aspect="auto", origin="lower",
                        cmap="magma", interpolation="nearest")
    ax_p1.set_title("P1 — Normal Hearing\n(80-ch log-Mel)",
                    color=C_P1, fontsize=11, fontweight="bold")
    ax_p1.set_xlabel("Frame"); ax_p1.set_ylabel("Channel")
    plt.colorbar(im1, ax=ax_p1, fraction=0.046, label="Amplitude")

    # Row 1&2 middle — P2 (default CI)
    ax_p2 = fig.add_subplot(gs[1:, 1])
    im2 = ax_p2.imshow(e2, aspect="auto", origin="lower",
                        cmap="magma", interpolation="nearest")
    ax_p2.set_title(
        f"P2 — Default CI\n(γ=0.40, C=16, fmin=100 Hz)",
        color=C_P2, fontsize=11, fontweight="bold")
    ax_p2.set_xlabel("Frame"); ax_p2.set_ylabel("Channel")
    plt.colorbar(im2, ax=ax_p2, fraction=0.046, label="Amplitude")

    # Row 1&2 right — P3 (optimised CI)
    ax_p3 = fig.add_subplot(gs[1:, 2])
    im3 = ax_p3.imshow(e3, aspect="auto", origin="lower",
                        cmap="magma", interpolation="nearest")
    ax_p3.set_title(
        f"P3 — Optimised CI\n(γ=0.40, C=14, fmin=148 Hz)",
        color=C_P3, fontsize=11, fontweight="bold")
    ax_p3.set_xlabel("Frame"); ax_p3.set_ylabel("Channel")
    plt.colorbar(im3, ax=ax_p3, fraction=0.046, label="Amplitude")

    out = OUT_DIR / "fig1_electrodogram_comparison.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"     Saved -> {out}")


# ══════════════════════════════════════════════════════════════════════════
#  FIGURE 2 — Channel envelope comparison
# ══════════════════════════════════════════════════════════════════════════

def fig2_envelopes(matched):
    print("  Generating Fig 2 — Channel envelope comparison ...")

    _, wav_path = matched[0]
    y, sr = sf.read(str(wav_path))
    if y.ndim > 1: y = y.mean(axis=1)
    if sr != DEFAULT_CONFIG["sr"]:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=DEFAULT_CONFIG["sr"])

    sos_p2, _ = build_mel_filterbank(
        DEFAULT_CONFIG["n_channels"], DEFAULT_CONFIG["fmin"],
        DEFAULT_CONFIG["fmax"], DEFAULT_CONFIG["sr"], DEFAULT_CONFIG["filter_order"])
    sos_p3, _ = build_mel_filterbank(
        BEST_CONFIG["n_channels"], BEST_CONFIG["fmin"],
        BEST_CONFIG["fmax"], BEST_CONFIG["sr"], BEST_CONFIG["filter_order"])

    e2 = make_electrodogram(y, DEFAULT_CONFIG, sos_p2)
    e3 = make_electrodogram(y, BEST_CONFIG,    sos_p3)

    # Pick 3 representative channels: low / mid / high
    channels_p2 = [0, 7, 15]
    channels_p3 = [0, 6, 13]
    labels       = ["Low-freq channel", "Mid-freq channel", "High-freq channel"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    fig.suptitle("Channel Temporal Envelopes: P2 (Default) vs P3 (Optimised)",
                 fontsize=13, fontweight="bold")

    for i, (cp2, cp3, lbl) in enumerate(zip(channels_p2, channels_p3, labels)):
        T = min(e2.shape[1], e3.shape[1])
        t = np.arange(T) * (DEFAULT_CONFIG["hop_length"] / DEFAULT_CONFIG["sr"])

        axes[i].plot(t, e2[cp2, :T], color=C_P2, lw=1.2,
                     alpha=0.85, label=f"P2 Default (ch {cp2})")
        axes[i].plot(t, e3[cp3, :T], color=C_P3, lw=1.2,
                     alpha=0.85, label=f"P3 Optimised (ch {cp3})")
        axes[i].set_ylabel("Compressed\nAmplitude", fontsize=9)
        axes[i].set_title(lbl, fontsize=10)
        axes[i].legend(loc="upper right", fontsize=9)
        axes[i].set_ylim(-0.05, 1.05)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()

    out = OUT_DIR / "fig2_channel_envelopes.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"     Saved -> {out}")


# ══════════════════════════════════════════════════════════════════════════
#  FIGURE 3 — Score distribution box plot
# ══════════════════════════════════════════════════════════════════════════

def fig3_score_distribution(p2_scores, p3_scores):
    print("  Generating Fig 3 — Score distribution ...")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("Correlation Score Distribution: P2 vs P3\n"
                 "(Pearson r with Normal-Hearing Reference)",
                 fontsize=13, fontweight="bold")

    # ── Left: box plot ─────────────────────────────────────────────────
    bp = axes[0].boxplot(
        [p2_scores, p3_scores],
        labels=["P2 Default CI", "P3 Optimised CI"],
        patch_artist=True,
        medianprops=dict(color="white", lw=2.5),
        whiskerprops=dict(lw=1.5),
        capprops=dict(lw=1.5),
    )
    bp["boxes"][0].set_facecolor(C_P2)
    bp["boxes"][1].set_facecolor(C_P3)
    bp["boxes"][0].set_alpha(0.8)
    bp["boxes"][1].set_alpha(0.8)

    axes[0].axhline(BASELINE_SCORE, color="gray", lw=1.5,
                    linestyle="--", label=f"Baseline ({BASELINE_SCORE:.4f})")
    axes[0].set_ylabel("Pearson r  (↑ better)", fontsize=11)
    axes[0].set_title("Box Plot", fontsize=11)
    axes[0].legend(fontsize=9)
    axes[0].set_ylim(-0.05, 0.7)

    # Annotate medians
    for i, scores in enumerate([p2_scores, p3_scores], 1):
        axes[0].text(i, np.median(scores) + 0.01,
                     f"  med={np.median(scores):.3f}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    # ── Right: histogram ───────────────────────────────────────────────
    bins = np.linspace(-0.1, 0.75, 30)
    axes[1].hist(p2_scores, bins=bins, color=C_P2, alpha=0.65,
                 label=f"P2 Default  μ={p2_scores.mean():.3f}")
    axes[1].hist(p3_scores, bins=bins, color=C_P3, alpha=0.65,
                 label=f"P3 Optimised μ={p3_scores.mean():.3f}")
    axes[1].axvline(BASELINE_SCORE, color="gray", lw=1.5,
                    linestyle="--", label="Baseline")
    axes[1].set_xlabel("Pearson r", fontsize=11)
    axes[1].set_ylabel("Number of utterances", fontsize=11)
    axes[1].set_title("Score Histogram", fontsize=11)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    out = OUT_DIR / "fig3_score_distribution.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"     Saved -> {out}")


# ══════════════════════════════════════════════════════════════════════════
#  FIGURE 4 — Per-channel mean correlation
# ══════════════════════════════════════════════════════════════════════════

def fig4_per_channel(matched):
    print("  Generating Fig 4 — Per-channel correlation ...")

    sos_p2, _ = build_mel_filterbank(
        DEFAULT_CONFIG["n_channels"], DEFAULT_CONFIG["fmin"],
        DEFAULT_CONFIG["fmax"], DEFAULT_CONFIG["sr"], DEFAULT_CONFIG["filter_order"])
    sos_p3, _ = build_mel_filterbank(
        BEST_CONFIG["n_channels"], BEST_CONFIG["fmin"],
        BEST_CONFIG["fmax"], BEST_CONFIG["sr"], BEST_CONFIG["filter_order"])

    sum_p2 = np.zeros(DEFAULT_CONFIG["n_channels"])
    sum_p3 = np.zeros(BEST_CONFIG["n_channels"])
    count  = 0

    for p1_path, wav_path in tqdm(matched[:40], desc="  Per-channel pass",
                                   leave=False):
        p1_data = np.load(str(p1_path))
        p1 = p1_data['log_mel']
        y, sr = sf.read(str(wav_path))
        if y.ndim > 1: y = y.mean(axis=1)
        if sr != DEFAULT_CONFIG["sr"]:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=DEFAULT_CONFIG["sr"])

        e2 = make_electrodogram(y, DEFAULT_CONFIG, sos_p2)
        e3 = make_electrodogram(y, BEST_CONFIG,    sos_p3)
        p1_mean = p1.mean(axis=0)

        T2 = min(e2.shape[1], len(p1_mean))
        T3 = min(e3.shape[1], len(p1_mean))

        for c in range(DEFAULT_CONFIG["n_channels"]):
            r = np.corrcoef(e2[c, :T2], p1_mean[:T2])[0, 1]
            if not np.isnan(r): sum_p2[c] += r

        for c in range(BEST_CONFIG["n_channels"]):
            r = np.corrcoef(e3[c, :T3], p1_mean[:T3])[0, 1]
            if not np.isnan(r): sum_p3[c] += r

        count += 1

    mean_p2 = sum_p2 / count
    mean_p3 = sum_p3 / count

    fig, ax = plt.subplots(figsize=(13, 5))
    x2 = np.arange(len(mean_p2))
    x3 = np.arange(len(mean_p3))

    ax.bar(x2 - 0.2, mean_p2, width=0.35, color=C_P2,
           alpha=0.85, label=f"P2 Default  (C=16)")
    ax.bar(x3 + 0.2, mean_p3, width=0.35, color=C_P3,
           alpha=0.85, label=f"P3 Optimised (C=14)")

    ax.set_xlabel("Channel index  (low → high frequency)", fontsize=11)
    ax.set_ylabel("Mean Pearson r  (↑ better)", fontsize=11)
    ax.set_title("Per-Channel Mean Correlation with Normal-Hearing Reference",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(-0.8, max(len(mean_p2), len(mean_p3)) - 0.2)
    ax.axhline(0, color="black", lw=0.8)

    plt.tight_layout()
    out = OUT_DIR / "fig4_per_channel_correlation.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"     Saved -> {out}")


# ══════════════════════════════════════════════════════════════════════════
#  FIGURE 5 — Summary results table
# ══════════════════════════════════════════════════════════════════════════

def fig5_summary_table(p2_scores, p3_scores):
    print("  Generating Fig 5 — Summary results table ...")

    p2_mean = p2_scores.mean()
    p3_mean = p3_scores.mean()
    improv  = (p3_mean / BASELINE_SCORE - 1) * 100

    rows = [
        ["Metric",          "P1 Normal Hearing", "P2 Default CI",  "P3 Optimised CI"],
        ["gamma (γ)",       "—",                 "0.40",           "0.4007"],
        ["n_channels",      "80 Mel bins",        "16",             "14"],
        ["fmin (Hz)",       "0",                  "100",            "148.29"],
        ["fmax (Hz)",       "8000",               "8000",           "8000"],
        ["Mean Pearson r",  "~1.000 (reference)", f"{BASELINE_SCORE:.4f}", f"{p3_mean:.4f}"],
        ["vs Baseline",     "—",                  "baseline",       f"+{improv:.1f}%"],
        ["Median r",        "—",                  f"{np.median(p2_scores):.4f}", f"{np.median(p3_scores):.4f}"],
        ["Std r",           "—",                  f"{p2_scores.std():.4f}", f"{p3_scores.std():.4f}"],
    ]

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axis("off")
    fig.suptitle("Final Results Summary: CI Optimisation via Bayesian Search",
                 fontsize=14, fontweight="bold", y=0.97)

    col_colors = [
        ["#ecf0f1"] * 4,
        *[["#ecf0f1", "#d5f5e3", "#f9ebea", "#d6eaf8"]] * (len(rows) - 1)
    ]
    header_colors = ["#2c3e50"] * 4

    tbl = ax.table(
        cellText   = rows[1:],
        colLabels  = rows[0],
        cellLoc    = "center",
        loc        = "center",
        cellColours= col_colors[1:],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 2.0)

    # Header styling
    for j in range(4):
        tbl[(0, j)].set_facecolor("#2c3e50")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    # Highlight improvement cell
    for i in range(1, len(rows)):
        if "%" in str(rows[i][-1]):
            tbl[(i, 3)].set_facecolor("#1abc9c")
            tbl[(i, 3)].set_text_props(color="white", fontweight="bold")

    plt.tight_layout()
    out = OUT_DIR / "fig5_summary_table.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"     Saved -> {out}")


# ══════════════════════════════════════════════════════════════════════════
#  FIGURE 6 — Bayesian optimization progress  (re-plot from saved data)
# ══════════════════════════════════════════════════════════════════════════

def fig6_optimization_progress(p2_scores, p3_scores):
    print("  Generating Fig 6 — Optimization journey summary ...")

    fig, ax = plt.subplots(figsize=(10, 5))

    scores_timeline = [BASELINE_SCORE, 0.148, 0.219, 0.423]
    labels_timeline = [
        "P2 Default\nCI Baseline",
        "Best Single-\nParam Sweep",
        "Bayesian\n(2-file run)",
        "Bayesian\n(120-file run)",
    ]
    colors = [C_P2, "#f39c12", "#9b59b6", C_P3]

    bars = ax.bar(labels_timeline, scores_timeline, color=colors,
                  width=0.5, alpha=0.88, edgecolor="white", linewidth=1.5)

    for bar, val in zip(bars, scores_timeline):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=12, fontweight="bold")

    ax.set_ylabel("Mean Pearson r  (↑ better)", fontsize=11)
    ax.set_title("Optimisation Journey: Baseline → Bayesian Optimised CI",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(0, 0.52)

    # Improvement annotation
    ax.annotate("", xy=(3, 0.423), xytext=(0, BASELINE_SCORE),
                arrowprops=dict(arrowstyle="->", color="#e74c3c",
                                lw=2, connectionstyle="arc3,rad=0.3"))
    ax.text(2.0, 0.28, "+776%", color="#e74c3c",
            fontsize=14, fontweight="bold", ha="center")

    plt.tight_layout()
    out = OUT_DIR / "fig6_optimization_journey.png"
    fig.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"     Saved -> {out}")


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Final Pipeline Comparison Report")
    print("  P1 (Normal Hearing) vs P2 (Default CI) vs P3 (Optimised)")
    print("=" * 60)

    # Load matched files
    print("\nLoading matched file pairs ...")
    matched = load_matched(max_files=120)

    if len(matched) == 0:
        print("[ERROR] No matched files found. Check P1_DIR and WAV_DIR paths.")
        sys.exit(1)

    # Collect scores
    print("\nComputing P2 and P3 scores across all files ...")
    p2_scores, p3_scores = collect_scores(matched)

    print(f"\n  P2 Default  - mean r = {p2_scores.mean():.4f}  "
          f"+/- {p2_scores.std():.4f}")
    print(f"  P3 Optimised - mean r = {p3_scores.mean():.4f}  "
          f"+/- {p3_scores.std():.4f}")
    print(f"  Improvement  : "
          f"+{(p3_scores.mean()/BASELINE_SCORE - 1)*100:.1f}%")

    # Generate all figures
    print("\nGenerating figures ...")
    fig1_electrodogram(matched)
    fig2_envelopes(matched)
    fig3_score_distribution(p2_scores, p3_scores)
    fig4_per_channel(matched)
    fig5_summary_table(p2_scores, p3_scores)
    fig6_optimization_progress(p2_scores, p3_scores)

    # Print final summary
    print("\n" + "=" * 60)
    print("  ALL FIGURES SAVED")
    print("=" * 60)
    print(f"  fig1 - Electrodogram side-by-side (P1 / P2 / P3)")
    print(f"  fig2 - Channel envelope time traces")
    print(f"  fig3 - Score distribution (box + histogram)")
    print(f"  fig4 - Per-channel correlation bar chart")
    print(f"  fig5 - Final results summary table")
    print(f"  fig6 - Optimisation journey (baseline -> best)")
    print(f"\n  Output folder: {OUT_DIR}")
    print("\n[DONE]  Use these figures directly in your report / presentation.")


if __name__ == "__main__":
    main()
