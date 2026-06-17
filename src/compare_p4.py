# -*- coding: utf-8 -*-
"""
compare_p4.py
==================================================
Final performance comparison script: P1 vs P2 vs P3 vs P4.
Aligns test utterances by UID and plots error rates and sentence accuracy.
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# Paths to the CSV files
P1_CSV = "results/p1/results_p1.csv"
P2_CSV = "results/p2/results_p2.csv"
P3_CSV = "results/p3/results_p3.csv"
P4_FIXED_CSV = "results/p4/results_p4.csv"
P4_RANDOM_CSV = "results/p4/results_p4_random.csv"
OUT_DIR = "results/p4"

os.makedirs(OUT_DIR, exist_ok=True)

# Color scheme
COLORS = {
    "P1": "#16A34A",  # green - Normal Hearing
    "P2": "#DC2626",  # red - Baseline CI
    "P3": "#D97706",  # orange - Optimized CI (Bayesian)
    "P4_Fixed": "#2563EB",  # blue - Learnable CI (Fixed carrier)
    "P4_Random": "#7C3AED"  # purple - Learnable CI (Random carrier)
}

def load_csv(path):
    if not os.path.exists(path):
        print(f"[WARNING] File not found: {path}")
        return {}
    results = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            results[row["uid"]] = {
                "cer": float(row["cer"]),
                "wer": float(row["wer"]),
                "exact": int(row["exact"]),
                "ref": row["reference"],
                "pred": row["predicted"]
            }
    return results

def main():
    print("=" * 60)
    print("  ASR Performance Comparison: P1 vs P2 vs P3 vs P4")
    print("=" * 60)

    p1_data = load_csv(P1_CSV)
    p2_data = load_csv(P2_CSV)
    p3_data = load_csv(P3_CSV)
    p4_fix_data = load_csv(P4_FIXED_CSV)
    p4_ran_data = load_csv(P4_RANDOM_CSV)

    # Match by common UIDs
    uids = sorted(list(set(p1_data.keys()) & set(p2_data.keys()) & set(p3_data.keys()) & set(p4_fix_data.keys()) & set(p4_ran_data.keys())))
    print(f"Matched {len(uids)} test utterances across all 5 configurations.")
    
    if len(uids) == 0:
        print("[ERROR] No matched UIDs found.")
        return

    # Extract lists of scores
    metrics = {
        "P1": {"cer": [], "wer": [], "exact": []},
        "P2": {"cer": [], "wer": [], "exact": []},
        "P3": {"cer": [], "wer": [], "exact": []},
        "P4 (Fixed)": {"cer": [], "wer": [], "exact": []},
        "P4 (Random)": {"cer": [], "wer": [], "exact": []}
    }

    for uid in uids:
        metrics["P1"]["cer"].append(p1_data[uid]["cer"])
        metrics["P1"]["wer"].append(p1_data[uid]["wer"])
        metrics["P1"]["exact"].append(p1_data[uid]["exact"])

        metrics["P2"]["cer"].append(p2_data[uid]["cer"])
        metrics["P2"]["wer"].append(p2_data[uid]["wer"])
        metrics["P2"]["exact"].append(p2_data[uid]["exact"])

        metrics["P3"]["cer"].append(p3_data[uid]["cer"])
        metrics["P3"]["wer"].append(p3_data[uid]["wer"])
        metrics["P3"]["exact"].append(p3_data[uid]["exact"])

        metrics["P4 (Fixed)"]["cer"].append(p4_fix_data[uid]["cer"])
        metrics["P4 (Fixed)"]["wer"].append(p4_fix_data[uid]["wer"])
        metrics["P4 (Fixed)"]["exact"].append(p4_fix_data[uid]["exact"])

        metrics["P4 (Random)"]["cer"].append(p4_ran_data[uid]["cer"])
        metrics["P4 (Random)"]["wer"].append(p4_ran_data[uid]["wer"])
        metrics["P4 (Random)"]["exact"].append(p4_ran_data[uid]["exact"])

    # Compute means
    summary = {}
    for pipe, val in metrics.items():
        summary[pipe] = {
            "mean_cer": np.mean(val["cer"]) * 100,
            "mean_wer": np.mean(val["wer"]) * 100,
            "sent_acc": np.mean(val["exact"]) * 100
        }

    # Print summary table
    print("\n  ASR EVALUATION SUMMARY TABLE (TEST SET)")
    print("-" * 75)
    print(f"  Configuration             |  Mean CER  |  Mean WER  |  Sentence Accuracy")
    print("-" * 75)
    for pipe, vals in summary.items():
        print(f"  {pipe:25} |  {vals['mean_cer']:7.2f}% |  {vals['mean_wer']:7.2f}% |  {vals['sent_acc']:7.2f}%")
    print("-" * 75)

    # Recovery scores (How much of the baseline-to-CI drop was restored)
    # drop_base = P2 - P1
    # drop_opt = P3/P4 - P1
    # recovery = (drop_base - drop_opt) / drop_base * 100
    p1_cer, p2_cer = summary["P1"]["mean_cer"], summary["P2"]["mean_cer"]
    p3_cer, p4_cer = summary["P3"]["mean_cer"], summary["P4 (Fixed)"]["mean_cer"]
    
    cer_drop_p2 = p2_cer - p1_cer
    cer_recovery_p3 = (p2_cer - p3_cer) / cer_drop_p2 * 100
    cer_recovery_p4 = (p2_cer - p4_cer) / cer_drop_p2 * 100

    print(f"  ASR Intelligibility Recovery (P3 vs P4):")
    print(f"    P3 Optimized CI CER Recovery: {cer_recovery_p3:.1f}%")
    print(f"    P4 Learnable CI CER Recovery: {cer_recovery_p4:.1f}%")
    print("-" * 75)

    # Save summary to CSV
    summary_path = os.path.join(OUT_DIR, "p4_metrics_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Configuration", "Mean CER", "Mean WER", "Sentence Accuracy"])
        for pipe, vals in summary.items():
            writer.writerow([pipe, f"{vals['mean_cer']:.2f}%", f"{vals['mean_wer']:.2f}%", f"{vals['sent_acc']:.2f}%"])
    print(f"Saved summary metrics to: {summary_path}")

    # Plot results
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
    })

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = ["CER", "WER", "Sentence Acc"]
    x = np.arange(len(labels))
    width = 0.15

    rects1 = ax.bar(x - 2*width, [summary["P1"]["mean_cer"], summary["P1"]["mean_wer"], summary["P1"]["sent_acc"]], width, label="P1 Normal Hearing", color=COLORS["P1"])
    rects2 = ax.bar(x - width, [summary["P2"]["mean_cer"], summary["P2"]["mean_wer"], summary["P2"]["sent_acc"]], width, label="P2 Baseline CI", color=COLORS["P2"])
    rects3 = ax.bar(x, [summary["P3"]["mean_cer"], summary["P3"]["mean_wer"], summary["P3"]["sent_acc"]], width, label="P3 Optimized CI", color=COLORS["P3"])
    rects4 = ax.bar(x + width, [summary["P4 (Fixed)"]["mean_cer"], summary["P4 (Fixed)"]["mean_wer"], summary["P4 (Fixed)"]["sent_acc"]], width, label="P4 Learnable CI (Fixed)", color=COLORS["P4_Fixed"])
    rects5 = ax.bar(x + 2*width, [summary["P4 (Random)"]["mean_cer"], summary["P4 (Random)"]["mean_wer"], summary["P4 (Random)"]["sent_acc"]], width, label="P4 Learnable CI (Random)", color=COLORS["P4_Random"])

    ax.set_ylabel("Percentage (%)")
    ax.set_title("TIMIT Test Set Performance Comparison across Pipelines")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:.0f}%"))
    ax.legend(loc="upper right", framealpha=0.9)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    autolabel(rects4)
    autolabel(rects5)

    plt.tight_layout()
    plot_path = os.path.join(OUT_DIR, "p4_pipeline_comparison.png")
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparative bar chart to: {plot_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
