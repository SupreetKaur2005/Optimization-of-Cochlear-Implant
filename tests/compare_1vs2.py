# -*- coding: utf-8 -*-
"""
plot_info_loss.py  --  P1 vs P2 Information Loss Comparison
============================================================
Standalone. Reads results_p1.csv + results_p2.csv, produces 6 plots
each saved separately showing exactly what CI encoding costs.

Usage:
    python plot_info_loss.py
"""

import os, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from collections import defaultdict

P1_CSV      = "results/p1/results_p1.csv"
P2_CSV      = "results/p2/results_p2.csv"
OUT_DIR     = "results/p2"
CI_CHANNELS = 16
P1_BANDS    = 80

BLUE   = "#2563EB"; TEAL   = "#0891B2"; GREEN  = "#16A34A"
RED    = "#DC2626"; ORANGE = "#EA580C"; GREY   = "#6B7280"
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

def save_fig(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  Saved -> {path}")
    return path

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

def utype(uid):
    if "_SA" in uid: return "SA"
    if "_SI" in uid: return "SI"
    return "SX"

def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{"uid": r["uid"], "cer": float(r["cer"]), "wer": float(r["wer"]),
                 "exact": int(r["exact"]), "reference": r["reference"],
                 "predicted": r["predicted"]} for r in csv.DictReader(f)]

# ---- load + align ----
print("Loading results...")
p1 = load_csv(P1_CSV)
p2 = load_csv(P2_CSV)
print(f"  P1: {len(p1)}  |  P2: {len(p2)} utterances")
p2_map  = {r["uid"]: r for r in p2}
matched = [(r, p2_map[r["uid"]]) for r in p1 if r["uid"] in p2_map]
print(f"  Matched: {len(matched)} utterances")

# ---- load + align ----
cer_e_p1, cer_n_p1 = [], []
cer_e_p2, cer_n_p2 = [], []
wer_e_p1, wer_n_p1 = [], []
wer_e_p2, wer_n_p2 = [], []

p1e, p2e = [], []
uids = []

for m in matched:
    uids.append(m[0]["uid"])
    # P1
    ref_p1 = m[0]["reference"]
    pred_p1 = m[0]["predicted"]
    e_c, n_c = levenshtein(list(pred_p1), list(ref_p1)), max(len(ref_p1), 1)
    e_w, n_w = levenshtein(pred_p1.split(), ref_p1.split()), max(len(ref_p1.split()), 1)
    cer_e_p1.append(e_c); cer_n_p1.append(n_c)
    wer_e_p1.append(e_w); wer_n_p1.append(n_w)
    p1e.append(m[0]["exact"])

    # P2
    ref_p2 = m[1]["reference"]
    pred_p2 = m[1]["predicted"]
    e_c, n_c = levenshtein(list(pred_p2), list(ref_p2)), max(len(ref_p2), 1)
    e_w, n_w = levenshtein(pred_p2.split(), ref_p2.split()), max(len(ref_p2.split()), 1)
    cer_e_p2.append(e_c); cer_n_p2.append(n_c)
    wer_e_p2.append(e_w); wer_n_p2.append(n_w)
    p2e.append(m[1]["exact"])

p1m = np.array(cer_e_p1) / np.array(cer_n_p1)
p2m = np.array(cer_e_p2) / np.array(cer_n_p2)
p1w = np.array(wer_e_p1) / np.array(wer_n_p1)
p2w = np.array(wer_e_p2) / np.array(wer_n_p2)
p1e = np.array(p1e)
p2e = np.array(p2e)

cer_delta = p2m - p1m
delta_pp  = cer_delta * 100

p1_cer = sum(cer_e_p1) / sum(cer_n_p1) * 100
p2_cer = sum(cer_e_p2) / sum(cer_n_p2) * 100
d_cer = p2_cer - p1_cer

p1_wer = sum(wer_e_p1) / sum(wer_n_p1) * 100
p2_wer = sum(wer_e_p2) / sum(wer_n_p2) * 100
d_wer = p2_wer - p1_wer

p1_acc = p1e.mean()*100; p2_acc = p2e.mean()*100; d_acc = p2_acc - p1_acc

n_deg = int((cer_delta >  0.01).sum())
n_imp = int((cer_delta < -0.01).sum())
n_sam = len(cer_delta) - n_deg - n_imp

base_style()

# ============================================================
# PLOT 1  --  Aggregate drop scorecards
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
ax.axis("off")
fig.suptitle("P1 -> P2: Aggregate Intelligibility Drop",
             fontsize=14, fontweight="bold", color="#111827")
for (label, pv1, pv2, drop, c1, c2), y in zip([
    ("CER",          p1_cer, p2_cer, d_cer, BLUE,  TEAL),
    ("WER",          p1_wer, p2_wer, d_wer, BLUE,  TEAL),
    ("Sentence Acc", p1_acc, p2_acc, d_acc, GREEN, "#0D9488"),
], [0.66, 0.34, 0.02]):
    ax.add_patch(plt.Rectangle((0.05,y),0.20,0.24, transform=ax.transAxes,
        facecolor=c1, alpha=0.12, edgecolor=c1, linewidth=2))
    ax.text(0.15, y+0.18, "P1 Normal", transform=ax.transAxes,
        ha="center", fontsize=8.5, color=c1, fontweight="bold", va="center")
    ax.text(0.15, y+0.09, f"{pv1:.1f}%", transform=ax.transAxes,
        ha="center", fontsize=18, color=c1, fontweight="bold", va="center")
    acol = RED if drop > 0 else GREEN
    ax.annotate("", xy=(0.40,y+0.12), xytext=(0.27,y+0.12),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color=acol, lw=2.5))
    ax.text(0.335, y+0.22, f"{drop:+.1f} pp", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=11, color=acol, fontweight="bold")
    ax.text(0.335, y+0.01,
        "CI encoding loss" if drop > 0 else "no loss",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=8, color=acol, fontstyle="italic")
    ax.add_patch(plt.Rectangle((0.42,y),0.20,0.24, transform=ax.transAxes,
        facecolor=c2, alpha=0.12, edgecolor=c2, linewidth=2))
    ax.text(0.52, y+0.18, "P2 CI", transform=ax.transAxes,
        ha="center", fontsize=8.5, color=c2, fontweight="bold", va="center")
    ax.text(0.52, y+0.09, f"{pv2:.1f}%", transform=ax.transAxes,
        ha="center", fontsize=18, color=c2, fontweight="bold", va="center")
    ax.text(0.68, y+0.12, label, transform=ax.transAxes,
        ha="left", va="center", fontsize=13, color="#374151", fontweight="bold")
ax.text(0.88, 0.88,
    f"n = {len(matched):,} utterances\n"
    f"{CI_CHANNELS} electrodes vs {P1_BANDS} Mel bands\n"
    f"Spectral info retained: {CI_CHANNELS/P1_BANDS*100:.0f}%",
    transform=ax.transAxes, ha="center", va="top", fontsize=10, color="#374151",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="#F3F4F6", edgecolor="#D1D5DB"))
fig.tight_layout()
save_fig(fig, "info_loss_01_scorecards.png")

# ============================================================
# PLOT 2  --  Per-utterance CER scatter (diagonal = no change)
# ============================================================
fig, ax = plt.subplots(figsize=(8, 7))
dmax = max(p1m.max(), p2m.max())*100 + 3
ax.fill_between([0,dmax],[0,dmax],[dmax,dmax], alpha=0.06, color="#EF4444", zorder=1)
ax.fill_between([0,dmax],[0,0],[0,dmax],       alpha=0.06, color="#22C55E", zorder=1)
sc = ax.scatter(p1m*100, p2m*100, c=delta_pp, cmap="RdYlGn_r",
                alpha=0.45, s=14, linewidths=0, vmin=-15, vmax=60, zorder=3)
ax.plot([0,dmax],[0,dmax], color="#6B7280", lw=1.5, ls="--", alpha=0.8,
        zorder=4, label="No change (P2 = P1)")
cbar = fig.colorbar(sc, ax=ax, label="delta CER (pp)", shrink=0.85, pad=0.02)
cbar.ax.tick_params(labelsize=9)
ax.set_xlim(0,dmax); ax.set_ylim(0,dmax)
ax.set_xlabel("P1 CER - Normal Hearing (%)")
ax.set_ylabel("P2 CER - CI Encoding (%)")
ax.set_title("Per-Utterance CER: P1 vs P2\n(above diagonal = CI encoding made it worse)")
ax.xaxis.set_major_formatter(pct_fmt); ax.yaxis.set_major_formatter(pct_fmt)
ax.legend(fontsize=10, framealpha=0.9)
ax.text(dmax*0.70, dmax*0.12, "CI better", fontsize=9,
        color="#15803D", alpha=0.75, fontstyle="italic")
ax.text(dmax*0.06, dmax*0.84, "CI worse",  fontsize=9,
        color="#B91C1C", alpha=0.75, fontstyle="italic")
ax.annotate(
    f"Degraded : {n_deg/len(cer_delta)*100:.1f}%\n"
    f"Unchanged: {n_sam/len(cer_delta)*100:.1f}%\n"
    f"Improved : {n_imp/len(cer_delta)*100:.1f}%",
    xy=(0.97,0.04), xycoords="axes fraction", ha="right", va="bottom", fontsize=9.5,
    bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#D1D5DB", alpha=0.95))
fig.suptitle("Information Loss: P1 -> P2", fontsize=11, color=GREY, y=1.01)
fig.tight_layout()
save_fig(fig, "info_loss_02_scatter.png")

# ============================================================
# PLOT 3  --  delta CER histogram
# ============================================================
fig, ax = plt.subplots(figsize=(9, 5))
bins = np.linspace(delta_pp.min()-0.5, min(delta_pp.max()+0.5,101), 44)
neg_m = delta_pp < 0; pos_m = delta_pp >= 0
if neg_m.any():
    ax.hist(delta_pp[neg_m], bins=bins, color="#22C55E", alpha=0.82,
            edgecolor="white", linewidth=0.3, label=f"Improved  (n={neg_m.sum()})")
if pos_m.any():
    ax.hist(delta_pp[pos_m], bins=bins, color="#EF4444", alpha=0.82,
            edgecolor="white", linewidth=0.3, label=f"Degraded  (n={pos_m.sum()})")
ax.axvline(0,               color="#1F2937", lw=1.8, zorder=5, label="No change")
ax.axvline(delta_pp.mean(), color=RED, lw=2.2, ls="--", zorder=5,
           label=f"Mean = {delta_pp.mean():+.1f} pp")
ax.axvline(np.median(delta_pp), color=ORANGE, lw=1.8, ls=":", zorder=5,
           label=f"Median = {np.median(delta_pp):+.1f} pp")
ax.set_xlabel("delta CER = CER_P2 - CER_P1 (percentage points)")
ax.set_ylabel("Number of Utterances")
ax.set_title("Distribution of CER Drop per Utterance\n"
             "(positive = CI encoding lost information)")
ax.xaxis.set_major_formatter(pct_fmt)
ax.legend(fontsize=10, framealpha=0.9)
ax.annotate(
    f"Mean   : {delta_pp.mean():+.1f} pp\n"
    f"Median : {np.median(delta_pp):+.1f} pp\n"
    f"Std    : {delta_pp.std():.1f} pp\n"
    f"Max    : {delta_pp.max():+.1f} pp",
    xy=(0.98,0.96), xycoords="axes fraction", ha="right", va="top", fontsize=9.5,
    bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#D1D5DB", alpha=0.95))
fig.suptitle("Information Loss: P1 -> P2", fontsize=11, color=GREY, y=1.01)
fig.tight_layout()
save_fig(fig, "info_loss_03_delta_hist.png")

# ============================================================
# PLOT 4  --  Cumulative CER overlay (shaded gap = loss)
# ============================================================
fig, ax = plt.subplots(figsize=(9, 6))
p1s = np.sort(p1m); p2s = np.sort(p2m)
pcts = np.linspace(0, 100, len(p1s))
ax.plot(p1s*100, pcts, color=BLUE, lw=2.5, label="P1 - Normal Hearing", zorder=4)
ax.plot(p2s*100, pcts, color=TEAL, lw=2.5, label="P2 - CI Baseline",    zorder=4)
ax.fill_betweenx(pcts, p1s*100, p2s*100, where=(p2s>=p1s),
                 alpha=0.22, color="#EF4444", label="CI loss (P2 worse)")
ax.fill_betweenx(pcts, p1s*100, p2s*100, where=(p2s<p1s),
                 alpha=0.22, color="#22C55E", label="CI gain (P2 better)")
p1med = np.median(p1m)*100; p2med = np.median(p2m)*100
ax.annotate("", xy=(p2med,50), xytext=(p1med,50),
            arrowprops=dict(arrowstyle="<->", color=RED, lw=2.0, mutation_scale=14))
ax.text((p1med+p2med)/2, 53,
        f"delta = {p2med-p1med:+.1f} pp at median",
        ha="center", fontsize=9.5, color=RED, fontweight="bold")
for q, lbl in [(25,"Q1"),(50,"Q2"),(75,"Q3")]:
    val = np.percentile(p2m,q)*100
    ax.axvline(val, color=GREY, lw=0.9, ls=":", alpha=0.7)
    ax.text(val+0.3, q-6, f"{lbl}\n{val:.1f}%", fontsize=8, color="#374151", va="top")
ax.set_xlabel("CER (%)"); ax.set_ylabel("Cumulative % of Utterances")
ax.set_title("Cumulative CER: Rightward Shift = Intelligibility Lost to CI\n"
             "(red shaded area is the information loss)")
ax.xaxis.set_major_formatter(pct_fmt); ax.yaxis.set_major_formatter(pct_fmt)
ax.set_xlim(0, max(p2s.max()*100+2, 80)); ax.set_ylim(0, 102)
ax.legend(fontsize=10, framealpha=0.9)
fig.suptitle("Information Loss: P1 -> P2", fontsize=11, color=GREY, y=1.01)
fig.tight_layout()
save_fig(fig, "info_loss_04_cumulative.png")

# ============================================================
# PLOT 5  --  Utterance fate pie
# ============================================================
fig, ax = plt.subplots(figsize=(8, 7))
both_perf = int(((p1m==0)&(p2m==0)).sum())
p1_lost   = int(((p1m==0)&(p2m >0)).sum())
ci_stable = int(((p1m >0)&(np.abs(cer_delta)<=0.05)).sum())
ci_bad    = int(((p1m >0)&(cer_delta >0.05)).sum())
ci_gain   = int((cer_delta<-0.05).sum())
nt        = len(cer_delta)
sizes  = [both_perf, p1_lost, ci_stable, ci_bad, ci_gain]
labels = [
    f"Both perfect\n{both_perf} ({both_perf/nt*100:.1f}%)",
    f"P1 perfect -> CI broken\n{p1_lost} ({p1_lost/nt*100:.1f}%) <- critical",
    f"Stable (|delta CER| <= 5pp)\n{ci_stable} ({ci_stable/nt*100:.1f}%)",
    f"CI significantly worse\n(delta CER > 5pp) {ci_bad} ({ci_bad/nt*100:.1f}%)",
    f"CI accidentally better\n{ci_gain} ({ci_gain/nt*100:.1f}%)",
]
colors  = ["#16A34A","#B91C1C","#93C5FD","#FCA5A5","#86EFAC"]
explode = (0.02, 0.10, 0.02, 0.05, 0.02)
wedges, texts, autotexts = ax.pie(
    sizes, labels=labels, colors=colors, autopct="%1.1f%%",
    startangle=100, explode=explode, pctdistance=0.68, labeldistance=1.22,
    textprops={"fontsize": 9}, wedgeprops={"edgecolor": "white", "linewidth": 1.8})
for at in autotexts:
    at.set_fontsize(9); at.set_fontweight("bold"); at.set_color("#1F2937")
ax.set_title(f"Utterance Fate: What Did CI Encoding Cost?\n(n = {nt:,})", pad=16)
fig.suptitle("Information Loss: P1 -> P2", fontsize=11, color=GREY, y=1.01)
fig.tight_layout()
save_fig(fig, "info_loss_05_fate_pie.png")

# ============================================================
# PLOT 6  --  Drop by utterance type + dialect
# ============================================================
DIALECT_NAMES = {
    "DR1":"New England","DR2":"Northern","DR3":"N. Midland",
    "DR4":"S. Midland", "DR5":"Southern","DR6":"New York",
    "DR7":"Western",    "DR8":"Army Brat",
}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Where Does the CI Drop Hit Hardest?",
             fontsize=14, fontweight="bold", color="#111827")

type_d = defaultdict(list)
for uid, d in zip(uids, delta_pp): type_d[utype(uid)].append(d)
ut_keys = ["SA","SI","SX"]
ut_lbl  = ["SA\n(Dialect)","SI\n(Speaker-Ind.)","SX\n(Speaker-Sp.)"]
ut_mu   = [np.mean(type_d[k]) for k in ut_keys]
ut_sd   = [np.std(type_d[k])  for k in ut_keys]
ut_n    = [len(type_d[k])     for k in ut_keys]
bars = ax1.bar(ut_lbl, ut_mu, color=[RED if v>0 else GREEN for v in ut_mu],
               width=0.45, edgecolor="white", zorder=3,
               yerr=ut_sd, capsize=7, error_kw={"elinewidth":1.8,"ecolor":"#374151"})
ax1.axhline(0, color="#1F2937", lw=1.4, zorder=4)
ax1.axhline(delta_pp.mean(), color=RED, lw=1.4, ls="--", alpha=0.55,
            label=f"Overall mean = {delta_pp.mean():+.1f} pp")
for bar, v, sd, n in zip(bars, ut_mu, ut_sd, ut_n):
    off = sd+0.8 if v>=0 else -(sd+2.0)
    ax1.text(bar.get_x()+bar.get_width()/2, v+off,
             f"{v:+.1f} pp\n(n={n})",
             ha="center", va="bottom" if v>=0 else "top",
             fontsize=10, fontweight="bold", color="#111827")
ax1.set_ylabel("Mean delta CER (pp)"); ax1.set_title("Drop by Utterance Type")
ax1.yaxis.set_major_formatter(pct_fmt); ax1.legend(fontsize=9, framealpha=0.9)

dial_d = defaultdict(list)
for uid, d in zip(uids, delta_pp): dial_d[uid.split("_")[0]].append(d)
drs      = sorted(dial_d.keys())
dr_mu    = [np.mean(dial_d[d]) for d in drs]
dr_sd    = [np.std(dial_d[d])  for d in drs]
dr_n     = [len(dial_d[d])     for d in drs]
dr_xlbl  = [f"{d}\n{DIALECT_NAMES.get(d,'')}" for d in drs]
dbars = ax2.bar(np.arange(len(drs)), dr_mu,
                color=[RED if v>0 else GREEN for v in dr_mu],
                width=0.55, edgecolor="white", zorder=3,
                yerr=dr_sd, capsize=5, error_kw={"elinewidth":1.5,"ecolor":"#374151"})
ax2.axhline(0, color="#1F2937", lw=1.4, zorder=4)
ax2.axhline(delta_pp.mean(), color=RED, lw=1.4, ls="--", alpha=0.55,
            label=f"Overall mean = {delta_pp.mean():+.1f} pp")
for bar, v, sd, n in zip(dbars, dr_mu, dr_sd, dr_n):
    off = sd+0.5 if v>=0 else -(sd+1.5)
    ax2.text(bar.get_x()+bar.get_width()/2, v+off,
             f"{v:+.1f}\n(n={n})",
             ha="center", va="bottom" if v>=0 else "top",
             fontsize=8.5, fontweight="bold", color="#111827")
ax2.set_xticks(np.arange(len(drs))); ax2.set_xticklabels(dr_xlbl, fontsize=9)
ax2.set_ylabel("Mean delta CER (pp)"); ax2.set_title("Drop by Dialect Region")
ax2.yaxis.set_major_formatter(pct_fmt); ax2.legend(fontsize=9, framealpha=0.9)
fig.tight_layout()
save_fig(fig, "info_loss_06_drop_breakdown.png")

# ---- summary ----
print()
print("=" * 55)
print("  Information Loss Summary  (P1 -> P2)")
print("=" * 55)
print(f"  delta CER      : {d_cer:+.2f} pp  ({p1_cer:.2f}% -> {p2_cer:.2f}%)")
print(f"  delta WER      : {d_wer:+.2f} pp  ({p1_wer:.2f}% -> {p2_wer:.2f}%)")
print(f"  delta Sent Acc : {d_acc:+.2f} pp  ({p1_acc:.2f}% -> {p2_acc:.2f}%)")
print(f"  Degraded  : {n_deg/len(cer_delta)*100:.1f}%")
print(f"  Unchanged : {n_sam/len(cer_delta)*100:.1f}%")
print(f"  Improved  : {n_imp/len(cer_delta)*100:.1f}%")
print(f"  Mean delta CER/utt   : {delta_pp.mean():+.2f} pp")
print(f"  Median delta CER/utt : {np.median(delta_pp):+.2f} pp")
print("=" * 55)
print("Done. 6 plots saved.")