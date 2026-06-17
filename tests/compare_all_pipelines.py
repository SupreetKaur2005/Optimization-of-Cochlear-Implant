# -*- coding: utf-8 -*-
"""
compare_all_pipelines.py  --  ASR Intelligibility Comparison: P1 vs P2 vs P3 vs P4
=============================================================================
Reads results_p1.csv, results_p2.csv, results_p3.csv, and results_p4.csv,
aligns the utterances, and produces comparative charts showing the performance
gains of both optimized CI strategies (P3 and P4) over the baseline CI strategy (P2).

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
P1_CSV = "results/p1/results_p1.csv"
P2_CSV = "results/p2/results_p2.csv"
P3_CSV = "results/p3/results_p3.csv"
P4_CSV = "results/p4/results_p4.csv"
OUT_DIR = "results"

# Colors
C_P1 = "#16A34A"  # green - Normal Hearing
C_P2 = "#DC2626"  # red - Baseline CI
C_P3 = "#F39C12"  # orange/yellow - Optimized CI (Bayesian)
C_P4 = "#2563EB"  # blue - Learnable CI (SincNet)
GREY = "#6B7280"

pct_fmt = FuncFormatter(lambda x, _: f"{x:.0f}%")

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
    print("  ASR Intelligibility Comparison Script: P1 vs P2 vs P3 vs P4")
    print("=" * 60)

    # Load results
    p1 = load_csv(P1_CSV)
    p2 = load_csv(P2_CSV)
    p3 = load_csv(P3_CSV)
    p4 = load_csv(P4_CSV)

    if p1 is None or p2 is None or p3 is None or p4 is None:
        print("[ERROR] Could not load all four CSV files. Make sure to run evaluation scripts first.")
        return

    print(f"Loaded: P1={len(p1)} | P2={len(p2)} | P3={len(p3)} | P4={len(p4)} utterances.")

    # Match by uid
    p2_map = {r["uid"]: r for r in p2}
    p3_map = {r["uid"]: r for r in p3}
    p4_map = {r["uid"]: r for r in p4}
    
    matched = []
    for r in p1:
        uid = r["uid"]
        if uid in p2_map and uid in p3_map and uid in p4_map:
            matched.append((r, p2_map[uid], p3_map[uid], p4_map[uid]))

    print(f"Matched {len(matched)} utterances across all four pipelines.")
    if len(matched) == 0:
        return

    # Extract metrics
    cer_e_p1, cer_n_p1 = [], []
    cer_e_p2, cer_n_p2 = [], []
    cer_e_p3, cer_n_p3 = [], []
    cer_e_p4, cer_n_p4 = [], []

    wer_e_p1, wer_n_p1 = [], []
    wer_e_p2, wer_n_p2 = [], []
    wer_e_p3, wer_n_p3 = [], []
    wer_e_p4, wer_n_p4 = [], []

    acc_p1 = []
    acc_p2 = []
    acc_p3 = []
    acc_p4 = []

    for m in matched:
        # P1
        ref_p1 = m[0]["reference"]
        pred_p1 = m[0]["predicted"]
        e_c, n_c = levenshtein(list(pred_p1), list(ref_p1)), max(len(ref_p1), 1)
        e_w, n_w = levenshtein(pred_p1.split(), ref_p1.split()), max(len(ref_p1.split()), 1)
        cer_e_p1.append(e_c); cer_n_p1.append(n_c)
        wer_e_p1.append(e_w); wer_n_p1.append(n_w)
        acc_p1.append(m[0]["exact"])

        # P2
        ref_p2 = m[1]["reference"]
        pred_p2 = m[1]["predicted"]
        e_c, n_c = levenshtein(list(pred_p2), list(ref_p2)), max(len(ref_p2), 1)
        e_w, n_w = levenshtein(pred_p2.split(), ref_p2.split()), max(len(ref_p2.split()), 1)
        cer_e_p2.append(e_c); cer_n_p2.append(n_c)
        wer_e_p2.append(e_w); wer_n_p2.append(n_w)
        acc_p2.append(m[1]["exact"])

        # P3
        ref_p3 = m[2]["reference"]
        pred_p3 = m[2]["predicted"]
        e_c, n_c = levenshtein(list(pred_p3), list(ref_p3)), max(len(ref_p3), 1)
        e_w, n_w = levenshtein(pred_p3.split(), ref_p3.split()), max(len(ref_p3.split()), 1)
        cer_e_p3.append(e_c); cer_n_p3.append(n_c)
        wer_e_p3.append(e_w); wer_n_p3.append(n_w)
        acc_p3.append(m[2]["exact"])

        # P4
        ref_p4 = m[3]["reference"]
        pred_p4 = m[3]["predicted"]
        e_c, n_c = levenshtein(list(pred_p4), list(ref_p4)), max(len(ref_p4), 1)
        e_w, n_w = levenshtein(pred_p4.split(), ref_p4.split()), max(len(ref_p4.split()), 1)
        cer_e_p4.append(e_c); cer_n_p4.append(n_c)
        wer_e_p4.append(e_w); wer_n_p4.append(n_w)
        acc_p4.append(m[3]["exact"])

    # Convert to numpy arrays for significance testing and plotting
    cers_p1 = np.array(cer_e_p1) / np.array(cer_n_p1)
    cers_p2 = np.array(cer_e_p2) / np.array(cer_n_p2)
    cers_p3 = np.array(cer_e_p3) / np.array(cer_n_p3)
    cers_p4 = np.array(cer_e_p4) / np.array(cer_n_p4)

    wers_p1 = np.array(wer_e_p1) / np.array(wer_n_p1)
    wers_p2 = np.array(wer_e_p2) / np.array(wer_n_p2)
    wers_p3 = np.array(wer_e_p3) / np.array(wer_n_p3)
    wers_p4 = np.array(wer_e_p4) / np.array(wer_n_p4)

    acc_p1 = np.array(acc_p1)
    acc_p2 = np.array(acc_p2)
    acc_p3 = np.array(acc_p3)
    acc_p4 = np.array(acc_p4)

    # Micro-average means (Sum of edits / Sum of ref lens) * 100
    mean_cer_p1 = sum(cer_e_p1) / sum(cer_n_p1) * 100
    mean_cer_p2 = sum(cer_e_p2) / sum(cer_n_p2) * 100
    mean_cer_p3 = sum(cer_e_p3) / sum(cer_n_p3) * 100
    mean_cer_p4 = sum(cer_e_p4) / sum(cer_n_p4) * 100

    mean_wer_p1 = sum(wer_e_p1) / sum(wer_n_p1) * 100
    mean_wer_p2 = sum(wer_e_p2) / sum(wer_n_p2) * 100
    mean_wer_p3 = sum(wer_e_p3) / sum(wer_n_p3) * 100
    mean_wer_p4 = sum(wer_e_p4) / sum(wer_n_p4) * 100

    mean_acc_p1 = acc_p1.mean() * 100
    mean_acc_p2 = acc_p2.mean() * 100
    mean_acc_p3 = acc_p3.mean() * 100
    mean_acc_p4 = acc_p4.mean() * 100

    print()
    print("  RESULTS COMPARISON TABLE (TEST SET)")
    print("-" * 75)
    print(f"  Pipeline         |  Mean CER  |  Mean WER  |  Sentence Acc")
    print("-" * 75)
    print(f"  P1 (Normal)      |  {mean_cer_p1:7.2f}% |  {mean_wer_p1:7.2f}% |  {mean_acc_p1:7.2f}%")
    print(f"  P2 (Baseline CI) |  {mean_cer_p2:7.2f}% |  {mean_wer_p2:7.2f}% |  {mean_acc_p2:7.2f}%")
    print(f"  P3 (Bayesian CI) |  {mean_cer_p3:7.2f}% |  {mean_wer_p3:7.2f}% |  {mean_acc_p3:7.2f}%")
    print(f"  P4 (Learnable CI)|  {mean_cer_p4:7.2f}% |  {mean_wer_p4:7.2f}% |  {mean_acc_p4:7.2f}%")
    print("-" * 75)

    # Recovery metrics
    cer_loss_p2 = mean_cer_p2 - mean_cer_p1
    
    cer_loss_p3 = mean_cer_p3 - mean_cer_p1
    cer_recovered_p3 = (cer_loss_p2 - cer_loss_p3) / max(cer_loss_p2, 1e-5) * 100
    wer_loss_p2 = mean_wer_p2 - mean_wer_p1
    wer_loss_p3 = mean_wer_p3 - mean_wer_p1
    wer_recovered_p3 = (wer_loss_p2 - wer_loss_p3) / max(wer_loss_p2, 1e-5) * 100
    acc_loss_p2 = mean_acc_p1 - mean_acc_p2
    acc_loss_p3 = mean_acc_p1 - mean_acc_p3
    acc_recovered_p3 = (acc_loss_p2 - acc_loss_p3) / max(acc_loss_p2, 1e-5) * 100

    cer_loss_p4 = mean_cer_p4 - mean_cer_p1
    cer_recovered_p4 = (cer_loss_p2 - cer_loss_p4) / max(cer_loss_p2, 1e-5) * 100
    wer_loss_p4 = mean_wer_p4 - mean_wer_p1
    wer_recovered_p4 = (wer_loss_p2 - wer_loss_p4) / max(wer_loss_p2, 1e-5) * 100
    acc_loss_p4 = mean_acc_p1 - mean_acc_p4
    acc_recovered_p4 = (acc_loss_p2 - acc_loss_p4) / max(acc_loss_p2, 1e-5) * 100

    print(f"  Bayesian CI (P3) Recovery over Baseline CI (P2):")
    print(f"    CER Loss Restored      : {cer_recovered_p3:.1f}%")
    print(f"    WER Loss Restored      : {wer_recovered_p3:.1f}%")
    print(f"    Sentence Acc Restored  : {acc_recovered_p3:.1f}%")
    print()
    print(f"  Learnable CI (P4) Recovery over Baseline CI (P2):")
    print(f"    CER Loss Restored      : {cer_recovered_p4:.1f}%")
    print(f"    WER Loss Restored      : {wer_recovered_p4:.1f}%")
    print(f"    Sentence Acc Restored  : {acc_recovered_p4:.1f}%")
    print("-" * 75)

    base_style()
    os.makedirs(OUT_DIR, exist_ok=True)

    # Plot 1: Main comparative bar chart + Cumulative CER
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("ASR Performance Comparison: NH (P1) vs Base CI (P2) vs Bayesian CI (P3) vs Learnable CI (P4)",
                 fontsize=15, fontweight="bold", y=0.98)

    # Bar chart (Left)
    labels = ["CER", "WER", "Sentence Acc"]
    p1_vals = [mean_cer_p1, mean_wer_p1, mean_acc_p1]
    p2_vals = [mean_cer_p2, mean_wer_p2, mean_acc_p2]
    p3_vals = [mean_cer_p3, mean_wer_p3, mean_acc_p3]
    p4_vals = [mean_cer_p4, mean_wer_p4, mean_acc_p4]

    x = np.arange(len(labels))
    width = 0.18

    rects1 = ax1.bar(x - 1.5*width, p1_vals, width, label="P1 Normal Hearing", color=C_P1, edgecolor="white", zorder=3)
    rects2 = ax1.bar(x - 0.5*width, p2_vals, width, label="P2 Baseline CI (16 ch)", color=C_P2, edgecolor="white", zorder=3)
    rects3 = ax1.bar(x + 0.5*width, p3_vals, width, label="P3 Bayesian CI (14 ch)", color=C_P3, edgecolor="white", zorder=3)
    rects4 = ax1.bar(x + 1.5*width, p4_vals, width, label="P4 Learnable CI (16 ch)", color=C_P4, edgecolor="white", zorder=3)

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
    autolabel(rects4)

    # Cumulative CER Plot (Right)
    p1s_sorted = np.sort(cers_p1)
    p2s_sorted = np.sort(cers_p2)
    p3s_sorted = np.sort(cers_p3)
    p4s_sorted = np.sort(cers_p4)
    pcts = np.linspace(0, 100, len(matched))

    ax2.plot(p1s_sorted * 100, pcts, color=C_P1, lw=2.2, label="P1 Normal Hearing", zorder=4)
    ax2.plot(p2s_sorted * 100, pcts, color=C_P2, lw=2.2, label="P2 Baseline CI", zorder=4)
    ax2.plot(p3s_sorted * 100, pcts, color=C_P3, lw=2.2, label="P3 Bayesian CI", zorder=4)
    ax2.plot(p4s_sorted * 100, pcts, color=C_P4, lw=2.2, label="P4 Learnable CI", zorder=4)

    # Shading the improvement area (P4 vs P2)
    ax2.fill_betweenx(pcts, p2s_sorted * 100, p4s_sorted * 100,
                     where=(p2s_sorted >= p4s_sorted), alpha=0.15, color=C_P4,
                     label="Learnable CI Gain (P4 vs P2)")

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
        writer.writerow(["P3 Bayesian CI", f"{mean_cer_p3:.2f}%", f"{mean_wer_p3:.2f}%", f"{mean_acc_p3:.2f}%"])
        writer.writerow(["P4 Learnable CI", f"{mean_cer_p4:.2f}%", f"{mean_wer_p4:.2f}%", f"{mean_acc_p4:.2f}%"])
        writer.writerow([])
        writer.writerow(["Pipeline Recovery metrics", "Value"])
        writer.writerow(["CER Loss Restored (P3 vs P2)", f"{cer_recovered_p3:.2f}%"])
        writer.writerow(["WER Loss Restored (P3 vs P2)", f"{wer_recovered_p3:.2f}%"])
        writer.writerow(["Sentence Acc Restored (P3 vs P2)", f"{acc_recovered_p3:.2f}%"])
        writer.writerow(["CER Loss Restored (P4 vs P2)", f"{cer_recovered_p4:.2f}%"])
        writer.writerow(["WER Loss Restored (P4 vs P2)", f"{wer_recovered_p4:.2f}%"])
        writer.writerow(["Sentence Acc Restored (P4 vs P2)", f"{acc_recovered_p4:.2f}%"])
    print(f"Saved summary metrics CSV to: {summary_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
