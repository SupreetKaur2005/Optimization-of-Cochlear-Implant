# -*- coding: utf-8 -*-
"""
compare_all_pipelines.py  --  ASR Intelligibility Comparison: P1 vs P2 vs P3
=============================================================================
Reads results_p1.csv, results_p2.csv, and results_p3.csv, aligns the utterances,
and produces comparative charts showing the performance gains of the optimized
CI strategy (P3) over the baseline CI strategy (P2) relative to Normal Hearing (P1).

Usage:
    py -3.12 tests/compare_all_pipelines.py
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from collections import defaultdict
from pathlib import Path

# Paths
P1_CSV = "results_p1.csv"
P2_CSV = "results_p2.csv"
P3_CSV = "results_p3.csv"
OUT_DIR = "results/p3"

# Colors
C_P1 = "#16A34A"  # green - Normal Hearing
C_P2 = "#DC2626"  # red - Baseline CI
C_P3 = "#2563EB"  # blue - Optimized CI
GREY = "#6B7280"

pct_fmt = FuncFormatter(lambda x, _: f"{x:.0f}%")

def base_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.facecolor": "#FAFAFA", "figure.facecolor": "white",
        "axes.edgecolor": "#D1D5DB", "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": "#E5E7EB",
        "grid.linewidth": 0.6, "grid.alpha": 1.0, "axes.axisbelow": True,
        "xtick.color": "#374151", "ytick.color": "#374151",
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.labelsize": 11, "axes.labelcolor": "#1F2937",
        "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlecolor": "#111827",
    })

def load_csv(path):
    if not os.path.exists(path):
        print(f"[ERROR] CSV not found: {path}")
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return [{"uid": r["uid"], "cer": float(r["cer"]), "wer": float(r["wer"]),
                 "exact": int(r["exact"]), "reference": r["reference"],
                 "predicted": r["predicted"]} for r in csv.DictReader(f)]

def main():
    print("=" * 60)
    print("  ASR Intelligibility Comparison Script: P1 vs P2 vs P3")
    print("=" * 60)

    # Load results
    p1 = load_csv(P1_CSV)
    p2 = load_csv(P2_CSV)
    p3 = load_csv(P3_CSV)

    if p1 is None or p2 is None or p3 is None:
        print("[ERROR] Could not load all three CSV files. Make sure to run evaluation scripts first.")
        return

    print(f"Loaded: P1={len(p1)} | P2={len(p2)} | P3={len(p3)} utterances.")

    # Match by uid
    p2_map = {r["uid"]: r for r in p2}
    p3_map = {r["uid"]: r for r in p3}
    
    matched = []
    for r in p1:
        uid = r["uid"]
        if uid in p2_map and uid in p3_map:
            matched.append((r, p2_map[uid], p3_map[uid]))

    print(f"Matched {len(matched)} utterances across all three pipelines.")
    if len(matched) == 0:
        return

    # Extract metrics
    cers_p1 = np.array([m[0]["cer"] for m in matched])
    cers_p2 = np.array([m[1]["cer"] for m in matched])
    cers_p3 = np.array([m[2]["cer"] for m in matched])

    wers_p1 = np.array([m[0]["wer"] for m in matched])
    wers_p2 = np.array([m[1]["wer"] for m in matched])
    wers_p3 = np.array([m[2]["wer"] for m in matched])

    acc_p1 = np.array([m[0]["exact"] for m in matched])
    acc_p2 = np.array([m[1]["exact"] for m in matched])
    acc_p3 = np.array([m[2]["exact"] for m in matched])

    # Means
    mean_cer_p1, mean_cer_p2, mean_cer_p3 = cers_p1.mean()*100, cers_p2.mean()*100, cers_p3.mean()*100
    mean_wer_p1, mean_wer_p2, mean_wer_p3 = wers_p1.mean()*100, wers_p2.mean()*100, wers_p3.mean()*100
    mean_acc_p1, mean_acc_p2, mean_acc_p3 = acc_p1.mean()*100, acc_p2.mean()*100, acc_p3.mean()*100

    print()
    print("  RESULTS COMPARISON TABLE (TEST SET)")
    print("-" * 60)
    print(f"  Pipeline    |  Mean CER  |  Mean WER  |  Sentence Acc")
    print("-" * 60)
    print(f"  P1 (Normal) |  {mean_cer_p1:7.2f}% |  {mean_wer_p1:7.2f}% |  {mean_acc_p1:7.2f}%")
    print(f"  P2 (Base CI)|  {mean_cer_p2:7.2f}% |  {mean_wer_p2:7.2f}% |  {mean_acc_p2:7.2f}%")
    print(f"  P3 (Opt CI) |  {mean_cer_p3:7.2f}% |  {mean_wer_p3:7.2f}% |  {mean_acc_p3:7.2f}%")
    print("-" * 60)

    # Recovery metrics
    cer_loss_p2 = mean_cer_p2 - mean_cer_p1
    cer_loss_p3 = mean_cer_p3 - mean_cer_p1
    cer_recovered = (cer_loss_p2 - cer_loss_p3) / max(cer_loss_p2, 1e-5) * 100

    wer_loss_p2 = mean_wer_p2 - mean_wer_p1
    wer_loss_p3 = mean_wer_p3 - mean_wer_p1
    wer_recovered = (wer_loss_p2 - wer_loss_p3) / max(wer_loss_p2, 1e-5) * 100

    acc_loss_p2 = mean_acc_p1 - mean_acc_p2
    acc_loss_p3 = mean_acc_p1 - mean_acc_p3
    acc_recovered = (acc_loss_p2 - acc_loss_p3) / max(acc_loss_p2, 1e-5) * 100

    print(f"  Optimized CI (P3) Recovery over Baseline CI (P2):")
    print(f"    CER Loss Restored      : {cer_recovered:.1f}%")
    print(f"    WER Loss Restored      : {wer_recovered:.1f}%")
    print(f"    Sentence Acc Restored  : {acc_recovered:.1f}%")
    print("-" * 60)

    base_style()
    os.makedirs(OUT_DIR, exist_ok=True)

    # Plot 1: Main comparative bar chart + Cumulative CER
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("ASR Performance Comparison: Normal Hearing (P1) vs Baseline CI (P2) vs Optimized CI (P3)",
                 fontsize=15, fontweight="bold", y=0.98)

    # Bar chart (Left)
    labels = ["CER", "WER", "Sentence Acc"]
    p1_vals = [mean_cer_p1, mean_wer_p1, mean_acc_p1]
    p2_vals = [mean_cer_p2, mean_wer_p2, mean_acc_p2]
    p3_vals = [mean_cer_p3, mean_wer_p3, mean_acc_p3]

    x = np.arange(len(labels))
    width = 0.25

    rects1 = ax1.bar(x - width, p1_vals, width, label="P1 Normal Hearing", color=C_P1, edgecolor="white", zorder=3)
    rects2 = ax1.bar(x, p2_vals, width, label="P2 Baseline CI (16 ch)", color=C_P2, edgecolor="white", zorder=3)
    rects3 = ax1.bar(x + width, p3_vals, width, label="P3 Optimized CI (14 ch)", color=C_P3, edgecolor="white", zorder=3)

    ax1.set_ylabel("Error Rate / Accuracy (%)")
    ax1.set_title("Aggregate ASR Metrics (Lower is better for CER/WER)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 110)
    ax1.yaxis.set_major_formatter(pct_fmt)
    ax1.legend(fontsize=10, loc="upper right")

    # Add values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax1.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, fontweight="bold")

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    # Cumulative CER Plot (Right)
    p1s_sorted = np.sort(cers_p1)
    p2s_sorted = np.sort(cers_p2)
    p3s_sorted = np.sort(cers_p3)
    pcts = np.linspace(0, 100, len(matched))

    ax2.plot(p1s_sorted * 100, pcts, color=C_P1, lw=2.5, label="P1 Normal Hearing", zorder=4)
    ax2.plot(p2s_sorted * 100, pcts, color=C_P2, lw=2.5, label="P2 Baseline CI", zorder=4)
    ax2.plot(p3s_sorted * 100, pcts, color=C_P3, lw=2.5, label="P3 Optimized CI", zorder=4)

    # Shading the improvement area
    ax2.fill_betweenx(pcts, p2s_sorted * 100, p3s_sorted * 100,
                     where=(p2s_sorted >= p3s_sorted), alpha=0.15, color=C_P3,
                     label="Intelligibility Gain (P3 vs P2)")

    ax2.set_xlabel("Character Error Rate (CER %)")
    ax2.set_ylabel("Cumulative % of Utterances")
    ax2.set_title("Cumulative CER Distribution (Leftward shift = Better)")
    ax2.xaxis.set_major_formatter(pct_fmt)
    ax2.yaxis.set_major_formatter(pct_fmt)
    ax2.set_xlim(0, max(p2s_sorted.max() * 100 + 2, 70))
    ax2.set_ylim(0, 102)
    ax2.legend(fontsize=10, loc="lower right")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "asr_pipeline_comparison.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"Saved comparative figure to: {out_path}")

    # Write summary CSV
    summary_path = os.path.join(OUT_DIR, "asr_metrics_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Pipeline", "Mean CER", "Mean WER", "Sentence Accuracy"])
        writer.writerow(["P1 Normal Hearing", f"{mean_cer_p1:.2f}%", f"{mean_wer_p1:.2f}%", f"{mean_acc_p1:.2f}%"])
        writer.writerow(["P2 Baseline CI", f"{mean_cer_p2:.2f}%", f"{mean_wer_p2:.2f}%", f"{mean_acc_p2:.2f}%"])
        writer.writerow(["P3 Optimized CI", f"{mean_cer_p3:.2f}%", f"{mean_wer_p3:.2f}%", f"{mean_acc_p3:.2f}%"])
        writer.writerow([])
        writer.writerow(["Optimized Recovery metrics", "Value"])
        writer.writerow(["CER Loss Restored (P3 vs P2)", f"{cer_recovered:.2f}%"])
        writer.writerow(["WER Loss Restored (P3 vs P2)", f"{wer_recovered:.2f}%"])
        writer.writerow(["Sentence Acc Restored (P3 vs P2)", f"{acc_recovered:.2f}%"])
    print(f"Saved summary metrics CSV to: {summary_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
