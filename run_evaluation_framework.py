# -*- coding: utf-8 -*-
"""
run_evaluation_framework.py
===========================
Executes the COMPLETE publication-ready evaluation framework for Pipeline 4 (differentiable CI)
in comparison to Pipeline 2 (baseline CI) and Pipeline 3 (ASR-optimized Bayesian CI).

Generates all required figures, tables, metrics, and saves deliverables to results/p4_new/.
"""

import os
import sys
import json

# Make sure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import math
import csv
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import soundfile as sf
import librosa
from pathlib import Path
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import sosfiltfilt, butter
import torchaudio.functional as TAF

def sosfilt_pytorch(x, sos):
    if not isinstance(sos, torch.Tensor):
        sos = torch.tensor(sos, dtype=x.dtype, device=x.device)
    for i in range(sos.shape[0]):
        b = sos[i, :3]
        a = sos[i, 3:]
        x = TAF.lfilter(x, a, b)
    return x

def sosfiltfilt_pytorch(x, sos):
    # Forward pass
    y = sosfilt_pytorch(x, sos)
    # Reverse
    y_rev = torch.flip(y, dims=[-1])
    # Backward pass
    y_rev = sosfilt_pytorch(y_rev, sos)
    # Reverse back
    y_final = torch.flip(y_rev, dims=[-1])
    return y_final

def resynthesize_noise_vocoder_pytorch(y, cfg, sos_list_np, sos_lp_np, device):
    # y: (B, L)
    B, L = y.shape
    dtype = y.dtype
    
    # 1. Pre-emphasis
    y_pe = torch.zeros_like(y)
    y_pe[:, 0] = y[:, 0]
    y_pe[:, 1:] = y[:, 1:] - cfg["pre_emph_alpha"] * y[:, :-1]
    
    # 2. Deterministic white noise carrier generation
    rng = np.random.default_rng(42)
    noise_np = rng.normal(0.0, 1.0, size=(1, L)).astype(np.float32)
    noise = torch.tensor(noise_np, dtype=dtype, device=device).expand(B, L)
    
    resynthesized = torch.zeros_like(y_pe)
    sos_lp = torch.tensor(sos_lp_np, dtype=dtype, device=device)
    
    for k, sos_bp_np in enumerate(sos_list_np):
        sos_bp = torch.tensor(sos_bp_np, dtype=dtype, device=device)
        
        # Bandpass filter original speech
        ch_signal = sosfiltfilt_pytorch(y_pe, sos_bp)
        
        # Extract envelope
        rectified = torch.abs(ch_signal)
        env = sosfiltfilt_pytorch(rectified, sos_lp)
        env = torch.clamp(env, min=0.0)
        
        # Compress dynamic range
        env_max = env.max(dim=-1, keepdim=True).values
        compressed = torch.where(env_max > 1e-10, env / (env_max + 1e-10), env)
        compressed = torch.pow(compressed, cfg["gamma"])
        
        # Filter noise carrier to matching band
        noise_ch = sosfiltfilt_pytorch(noise, sos_bp)
        
        # Modulate and accumulate
        resynthesized += noise_ch * compressed
        
    # Normalize RMS to match original audio level
    rms_orig = torch.sqrt(torch.mean(y ** 2, dim=-1, keepdim=True) + 1e-10)
    rms_resyn = torch.sqrt(torch.mean(resynthesized ** 2, dim=-1, keepdim=True) + 1e-10)
    resynthesized = resynthesized * (rms_orig / rms_resyn)
    
    return resynthesized

# Set reproducible seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Import existing helpers/architectures
from p4_processing import (
    P4Model, CNNBiLSTMCTC, TIMITRawDataset, char_vocab,
    collate_raw_fn, DifferentiableLogMel, greedy_decode_batch,
    ids_to_text, compute_cer_str, compute_wer
)
import p2_processing
from p3_processing import BEST_CONFIG as P3_CONFIG

# Output setup
OUT_DIR = Path(__file__).parent / "results" / "p4_new"
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "electrodograms").mkdir(parents=True, exist_ok=True)

# Color Scheme
C_P2 = "#E74C3C"       # Red
C_P3 = "#F39C12"       # Yellow/Orange
C_P4 = "#2563EB"       # Blue

# Broad Phonetic Classes
PHONETIC_CLASSES = {
    "Vowels": ['a', 'e', 'i', 'o', 'u'],
    "Stops": ['p', 'b', 't', 'd', 'k', 'g'],
    "Fricatives": ['f', 'v', 's', 'z', 'h'],
    "Nasals": ['m', 'n']
}
FRICATIVES_LIST = ['s', 'f', 'v', 'z']  # map to TIMIT-normalized character vocab subset

# ─────────────────────────────────────────────────────────────────────────────
# 1. Pipeline ASR Speech Evaluation (P2, P3, P4)
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline_eval(model_mode, p4_model, listener, log_mel_extractor, dataloader, device, chars):
    """
    Evaluates CER & WER for P2, P3, or P4.
    """
    total_cer_e, total_cer_n = 0, 0
    total_wer_e, total_wer_n = 0, 0
    all_cers = []
    predictions = []
    references = []
    
    # Pre-build filterbank and low-pass filter coefficients for P2/P3 to run GPU vocoding
    if model_mode == "P3":
        sos_list_np, _ = p2_processing.build_mel_filterbank(
            P3_CONFIG["n_channels"], P3_CONFIG["fmin"],
            P3_CONFIG["fmax"], P3_CONFIG["sr"], P3_CONFIG["filter_order"]
        )
        sos_lp_np = butter(P3_CONFIG["env_lp_order"], P3_CONFIG["env_lp_cutoff"] / (P3_CONFIG["sr"] / 2.0), btype="lowpass", output="sos")
    elif model_mode == "P2":
        sos_list_np, _ = p2_processing.build_mel_filterbank(
            p2_processing.CONFIG["n_channels"], p2_processing.CONFIG["fmin"],
            p2_processing.CONFIG["fmax"], p2_processing.CONFIG["sr"], p2_processing.CONFIG["filter_order"]
        )
        sos_lp_np = butter(p2_processing.CONFIG["env_lp_order"], p2_processing.CONFIG["env_lp_cutoff"] / (p2_processing.CONFIG["sr"] / 2.0), btype="lowpass", output="sos")

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Evaluating {model_mode}", leave=False):
            ys, labels, y_lens, label_lens, sentences, uids = batch
            ys_dev = ys.to(device)
            
            # Vocode audio according to pipeline style
            if model_mode == "P4":
                vocoded, _ = p4_model(ys_dev, y_lens)
            elif model_mode == "P3":
                vocoded = resynthesize_noise_vocoder_pytorch(ys_dev, P3_CONFIG, sos_list_np, sos_lp_np, device)
            else: # P2 (Default CI)
                vocoded = resynthesize_noise_vocoder_pytorch(ys_dev, p2_processing.CONFIG, sos_list_np, sos_lp_np, device)
            
            # Feature extraction
            log_mel_orig = log_mel_extractor(ys_dev)
            log_mel_voc = log_mel_extractor(vocoded)
            
            t_len = min(log_mel_orig.shape[-1], log_mel_voc.shape[-1])
            feat_orig = log_mel_orig[:, :, :t_len].transpose(1, 2)
            feat_voc = log_mel_voc[:, :, :t_len].transpose(1, 2)
            features = torch.stack([feat_orig, feat_voc], dim=2)
            
            logits = listener(features)
            feat_lens = [min(t_len, 1 + int(l.item()) // 160) for l in y_lens]
            decoded = greedy_decode_batch(logits, lengths=feat_lens, blank_id=0)
            
            for pred_ids, ref_text in zip(decoded, sentences):
                pred_text = ids_to_text(pred_ids, chars)
                cer_e, cer_n = compute_cer_str(pred_text, ref_text)
                wer_e, wer_n = compute_wer(pred_text, ref_text)
                
                total_cer_e += cer_e
                total_cer_n += cer_n
                total_wer_e += wer_e
                total_wer_n += wer_n
                
                all_cers.append(cer_e / max(cer_n, 1))
                predictions.append(pred_text)
                references.append(ref_text)
                
    final_cer = total_cer_e / max(total_cer_n, 1)
    final_wer = total_wer_e / max(total_wer_n, 1)
    return final_cer, final_wer, all_cers, references, predictions

# Paired Permutation Significance Test
def paired_permutation_test(scores_a, scores_b, num_permutations=10000):
    diff_observed = np.mean(scores_a) - np.mean(scores_b)
    pooled = np.array([scores_a, scores_b])
    n = len(scores_a)
    count = 0
    for _ in range(num_permutations):
        # randomly swap items between a and b
        swap = np.random.randint(0, 2, size=n)
        perm_a = pooled[swap, np.arange(n)]
        perm_b = pooled[1 - swap, np.arange(n)]
        diff_perm = np.mean(perm_a) - np.mean(perm_b)
        if abs(diff_perm) >= abs(diff_observed):
            count += 1
    p_value = count / num_permutations
    return p_value

# ─────────────────────────────────────────────────────────────────────────────
# 2. Alignment & Confusion Matrix Helpers
# ─────────────────────────────────────────────────────────────────────────────
def alignment_pairs(ref, pred):
    try:
        import Levenshtein
        ops = Levenshtein.editops(ref, pred)
    except ImportError:
        # Fallback simple alignment if Levenshtein is missing
        return zip(ref[:min(len(ref), len(pred))], pred[:min(len(ref), len(pred))])
    
    alignments = []
    ref_idx, pred_idx = 0, 0
    for op, r_i, p_i in ops:
        while ref_idx < r_i and pred_idx < p_i:
            alignments.append((ref[ref_idx], pred[pred_idx]))
            ref_idx += 1
            pred_idx += 1
        if op == 'replace':
            alignments.append((ref[r_i], pred[p_i]))
            ref_idx = r_i + 1
            pred_idx = p_i + 1
        elif op == 'delete':
            alignments.append((ref[r_i], '-'))
            ref_idx = r_i + 1
        elif op == 'insert':
            alignments.append(('-', pred[p_i]))
            pred_idx = p_i + 1
    while ref_idx < len(ref) and pred_idx < len(pred):
        alignments.append((ref[ref_idx], pred[pred_idx]))
        ref_idx += 1
        pred_idx += 1
    return alignments

def load_results_from_csv(csv_path, target_uids):
    if not os.path.exists(csv_path):
        return None
    try:
        import csv
        results_map = {}
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                results_map[row["uid"]] = {
                    "cer": float(row["cer"]),
                    "wer": float(row["wer"]),
                    "reference": row["reference"],
                    "predicted": row["predicted"]
                }
        
        # Verify we have all required target_uids
        total_cer_e, total_cer_n = 0, 0
        total_wer_e, total_wer_n = 0, 0
        all_cers = []
        references = []
        predictions = []
        
        for uid in target_uids:
            if uid not in results_map:
                print(f"[WARNING] UID {uid} not found in {csv_path}, falling back to evaluation.")
                return None
            res = results_map[uid]
            ref_text = res["reference"]
            pred_text = res["predicted"]
            
            # Recompute edits/lengths for exact micro-averaging and statistics
            cer_e, cer_n = compute_cer_str(pred_text, ref_text)
            wer_e, wer_n = compute_wer(pred_text, ref_text)
            
            total_cer_e += cer_e
            total_cer_n += cer_n
            total_wer_e += wer_e
            total_wer_n += wer_n
            
            all_cers.append(cer_e / max(cer_n, 1))
            references.append(ref_text)
            predictions.append(pred_text)
            
        final_cer = total_cer_e / max(total_cer_n, 1)
        final_wer = total_wer_e / max(total_wer_n, 1)
        return final_cer, final_wer, all_cers, references, predictions
    except Exception as e:
        print(f"[WARNING] Error loading {csv_path}: {e}, falling back to evaluation.")
        return None

# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION FLOW
# ─────────────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Evaluation Framework on Device: {device}")
    
    timit_root = "TIMIT"
    test_dir = Path(timit_root) / "TEST"
    checkpoint_listener = "checkpoints/asr_ctc_best.pt"
    checkpoint_p4 = "checkpoints/p4_model_p4p_filterbank.pt"
    if not os.path.exists(checkpoint_p4):
        checkpoint_p4 = "checkpoints/p4_model_best.pt"
    
    # Verify paths
    if not test_dir.exists():
        print(f"[ERROR] TIMIT directory invalid. Check {test_dir}")
        sys.exit(1)
    if not os.path.exists(checkpoint_listener):
        print(f"[ERROR] Objective Listener not found at {checkpoint_listener}")
        sys.exit(1)
        
    chars = char_vocab()
    test_paths = sorted(list(set(test_dir.rglob("*.WAV")) | set(test_dir.rglob("*.wav"))))
    
    print(f"Evaluating ASR performance on {len(test_paths)} test files...")
    test_ds = TIMITRawDataset(test_paths, chars)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=collate_raw_fn)
    
    # Load Models
    state = torch.load(checkpoint_listener, map_location=device, weights_only=True)
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    vocab_size = state["fc.weight"].shape[0] - 1
    listener = CNNBiLSTMCTC(n_mels=80, vocab_size=vocab_size, in_channels=2).to(device)
    listener.load_state_dict(state)
    listener.eval()
    
    p4_model = P4Model(n_channels=16, fmin=100.0, fmax=8000.0, sr=16000.0).to(device)
    if os.path.exists(checkpoint_p4):
        p4_model.load_state_dict(torch.load(checkpoint_p4, map_location=device))
        print("Loaded P4 optimized checkpoint successfully.")
    else:
        print("[WARNING] P4 model best checkpoint not found. Running with initial constraints.")
    p4_model.eval()
    
    log_mel_extractor = DifferentiableLogMel(sr=16000, n_mels=80).to(device)
    
    # =========================================================================
    # Section 1: MANDATORY PERFORMANCE EVALUATION
    # =========================================================================
    print("\n--- Running Section 1: ASR Evaluation & Stats ---")
    target_uids = [s["uid"] for s in test_ds.samples]
    
    # Try loading precomputed results from CSV to speed up execution
    p2_res = load_results_from_csv("results/p2/results_p2.csv", target_uids)
    if p2_res is not None:
        print("Loaded P2 evaluation results from CSV successfully.")
        p2_cer, p2_wer, p2_all, p2_refs, p2_preds = p2_res
    else:
        print("Evaluating P2 on-the-fly...")
        p2_cer, p2_wer, p2_all, p2_refs, p2_preds = run_pipeline_eval("P2", p4_model, listener, log_mel_extractor, test_loader, device, chars)
        
    p3_res = load_results_from_csv("results/p3/results_p3.csv", target_uids)
    if p3_res is not None:
        print("Loaded P3 evaluation results from CSV successfully.")
        p3_cer, p3_wer, p3_all, p3_refs, p3_preds = p3_res
    else:
        print("Evaluating P3 on-the-fly...")
        p3_cer, p3_wer, p3_all, p3_refs, p3_preds = run_pipeline_eval("P3", p4_model, listener, log_mel_extractor, test_loader, device, chars)
        
    p4_cer, p4_wer, p4_all, p4_refs, p4_preds = run_pipeline_eval("P4", p4_model, listener, log_mel_extractor, test_loader, device, chars)
    
    # Print Metrics
    print(f"P2 (Default CI)   - CER: {p2_cer*100:.2f}%, WER: {p2_wer*100:.2f}%")
    print(f"P3 (Bayesian CI)  - CER: {p3_cer*100:.2f}%, WER: {p3_wer*100:.2f}%")
    print(f"P4 (Differentiable) - CER: {p4_cer*100:.2f}%, WER: {p4_wer*100:.2f}%")
    
    # Paired Significance Tests
    p_p2_vs_p4 = paired_permutation_test(p2_all, p4_all)
    p_p3_vs_p4 = paired_permutation_test(p3_all, p4_all)
    print(f"Significance Testing (p-value): P2 vs P4 = {p_p2_vs_p4:.5f}, P3 vs P4 = {p_p3_vs_p4:.5f}")
    
    # Save CSV comparison
    comparison_csv = OUT_DIR / "cer_comparison.csv"
    with open(comparison_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Pipeline", "CER (%)", "WER (%)"])
        writer.writerow(["P2", f"{p2_cer*100:.2f}", f"{p2_wer*100:.2f}"])
        writer.writerow(["P3", f"{p3_cer*100:.2f}", f"{p3_wer*100:.2f}"])
        writer.writerow(["P4", f"{p4_cer*100:.2f}", f"{p4_wer*100:.2f}"])
        
    # Save JSON comparison
    comparison_json = OUT_DIR / "cer_comparison.json"
    with open(comparison_json, "w") as f:
        json.dump({
            "P2": {"CER": p2_cer, "WER": p2_wer},
            "P3": {"CER": p3_cer, "WER": p3_wer},
            "P4": {"CER": p4_cer, "WER": p4_wer},
            "statistical_significance": {
                "P2_vs_P4_pvalue": p_p2_vs_p4,
                "P3_vs_P4_pvalue": p_p3_vs_p4
            }
        }, f, indent=4)
        
    # =========================================================================
    # Section 2: ELECTRODOGRAM ANALYSIS
    # =========================================================================
    print("\n--- Running Section 2: Electrodogram Analysis ---")
    sample_wav = test_paths[0]
    y_sample, sr_sample = sf.read(str(sample_wav))
    if y_sample.ndim > 1:
        y_sample = y_sample.mean(axis=1)
    if sr_sample != 16000:
        y_sample = librosa.resample(y_sample, orig_sr=sr_sample, target_sr=16000)
        
    # Get P2 Electrodogram
    sos_p2, _ = p2_processing.build_mel_filterbank(
        p2_processing.CONFIG["n_channels"], p2_processing.CONFIG["fmin"],
        p2_processing.CONFIG["fmax"], p2_processing.CONFIG["sr"], p2_processing.CONFIG["filter_order"]
    )
    e2 = p2_processing.generate_electrodogram(y_sample, p2_processing.CONFIG)
    
    # Get P3 Electrodogram
    sos_p3, _ = p2_processing.build_mel_filterbank(
        P3_CONFIG["n_channels"], P3_CONFIG["fmin"],
        P3_CONFIG["fmax"], P3_CONFIG["sr"], P3_CONFIG["filter_order"]
    )
    y_pe_p3 = p2_processing.apply_pre_emphasis(y_sample, alpha=P3_CONFIG["pre_emph_alpha"])
    frames_p3 = []
    for sos in sos_p3:
        ch = sosfiltfilt(sos, y_pe_p3)
        env = p2_processing.extract_envelope(ch, P3_CONFIG["sr"], lp_cutoff=P3_CONFIG["env_lp_cutoff"], lp_order=P3_CONFIG["env_lp_order"])
        cmp = p2_processing.compress_dynamic_range(env, gamma=P3_CONFIG["gamma"])
        fr = p2_processing.downsample_to_frames(cmp, P3_CONFIG["hop_length"])
        frames_p3.append(fr)
    e3 = np.stack(frames_p3, axis=0)
    
    # Get P4 Electrodogram
    y_tensor = torch.tensor(y_sample, dtype=torch.float32).unsqueeze(0).to(device)
    y_lens = torch.tensor([y_tensor.shape[-1]], dtype=torch.long)
    with torch.no_grad():
        _, e4_tensor = p4_model(y_tensor, y_lens)
        e4 = e4_tensor[0].cpu().numpy()
        
    # Save Electrodogram Heatmaps
    for p_name, elec in [("P2", e2), ("P3", e3), ("P4", e4)]:
        fig, ax = plt.subplots(figsize=(8, 4))
        im = ax.imshow(elec, aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
        ax.set_title(f"{p_name} Electrodogram")
        ax.set_ylabel("Channel")
        ax.set_xlabel("Frame")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        fig.savefig(OUT_DIR / f"electrodograms/{p_name.lower()}_electrodogram.png", dpi=150)
        plt.close(fig)
        
    # Electrodogram Similarity Metrics
    def compute_similarity(elec1, elec2):
        # Resize to match temporal dimensions
        T = min(elec1.shape[1], elec2.shape[1])
        c1 = elec1[:, :T].ravel()
        c2 = elec2[:, :T].ravel()
        
        corr = np.corrcoef(c1, c2)[0, 1]
        cosine = np.dot(c1, c2) / (np.linalg.norm(c1) * np.linalg.norm(c2) + 1e-10)
        mse = np.mean((c1 - c2) ** 2)
        return corr, cosine, mse
    
    # P2 vs P4 and P3 vs P4 similarity metrics (zero pad/crop channels for matching size if needed)
    e2_matched = e2
    e3_matched = e3
    e4_matched = e4
    if e3.shape[0] != e4.shape[0]:
        # resize row axis (channel matching) by padding/clipping
        e3_matched = np.pad(e3, ((0, e4.shape[0] - e3.shape[0]), (0, 0)), mode='edge') if e4.shape[0] > e3.shape[0] else e3[:e4.shape[0], :]
        
    corr_2_4, cos_2_4, mse_2_4 = compute_similarity(e2_matched, e4_matched)
    corr_3_4, cos_3_4, mse_3_4 = compute_similarity(e3_matched, e4_matched)
    
    print(f"P2 vs P4 Similarity - Correlation: {corr_2_4:.4f}, Cosine: {cos_2_4:.4f}, MSE: {mse_2_4:.4f}")
    print(f"P3 vs P4 Similarity - Correlation: {corr_3_4:.4f}, Cosine: {cos_3_4:.4f}, MSE: {mse_3_4:.4f}")
    
    # =========================================================================
    # Section 3: COMPRESSION ANALYSIS
    # =========================================================================
    print("\n--- Running Section 3: Compression Analysis ---")
    with torch.no_grad():
        gammas = 0.2 + 0.6 * torch.sigmoid(p4_model.compression.w_gammas).cpu().numpy()
        
    # Save CSV
    gamma_csv = OUT_DIR / "learned_gamma.csv"
    with open(gamma_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Channel", "Learned Gamma"])
        for ch, g in enumerate(gammas, 1):
            writer.writerow([ch, f"{g:.4f}"])
            
    # Variability analysis
    mean_g = np.mean(gammas)
    std_g = np.std(gammas)
    range_g = np.max(gammas) - np.min(gammas)
    print(f"Gamma Stats - Mean: {mean_g:.4f}, Std: {std_g:.4f}, Range: {range_g:.4f}")
    
    # Save plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, 17), gammas, marker='o', color=C_P4, label="P4 Learned Gamma")
    ax.axhline(0.4, color=C_P2, linestyle="--", label="P2 Fixed (0.4)")
    ax.set_xticks(range(1, 17))
    ax.set_xlabel("Channel")
    ax.set_ylabel("Compression Gamma")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(OUT_DIR / "learned_gamma.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # Section 4: FILTERBANK ANALYSIS
    # =========================================================================
    print("\n--- Running Section 4: Filterbank Analysis ---")
    filter_len = p4_model.filterbank.filter_len
    sr = 16000.0
    f_axis = np.fft.rfftfreq(filter_len, d=1.0/sr)
    
    # Reconstruct filter responses
    with torch.no_grad():
        p4_f_low, p4_f_high = p4_model.filterbank.get_frequencies()
    
    half_len = (filter_len - 1) // 2
    t = torch.arange(-half_len, half_len + 1, dtype=torch.float32, device=device)
    window = p4_model.filterbank.hamming
    
    peak_frequencies = []
    effective_bandwidths = []
    
    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(16):
        f_low = p4_f_low[i] / sr
        f_high = p4_f_high[i] / sr
        sinc_low = 2.0 * f_low * torch.sinc(2.0 * f_low * t)
        sinc_high = 2.0 * f_high * torch.sinc(2.0 * f_high * t)
        h = (sinc_high - sinc_low) * window
        H = np.abs(np.fft.rfft(h.detach().cpu().numpy()))
        
        # Calculate Peak Freq
        peak_idx = np.argmax(H)
        peak_f = f_axis[peak_idx]
        peak_frequencies.append(peak_f)
        
        # Calculate Bandwidth (3dB points)
        max_val = H[peak_idx]
        thresh = max_val / np.sqrt(2) # 3dB down
        pass_indices = np.where(H >= thresh)[0]
        if len(pass_indices) > 0:
            bw = f_axis[pass_indices[-1]] - f_axis[pass_indices[0]]
        else:
            bw = (p4_f_high[i] - p4_f_low[i]).item()
        effective_bandwidths.append(bw)
        
        ax.plot(f_axis, 20 * np.log10(H + 1e-10), color=C_P4, alpha=0.7)
        
    ax.set_xlim(100, 8000)
    ax.set_ylim(-40, 10)
    ax.set_xscale('log')
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, alpha=0.3)
    fig.savefig(OUT_DIR / "learned_filters.png", dpi=150)
    plt.close(fig)
    
    # Save Peak Frequencies CSV
    peaks_csv = OUT_DIR / "filter_peaks.csv"
    with open(peaks_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Channel", "Peak Frequency (Hz)"])
        for ch, p_f in enumerate(peak_frequencies, 1):
            writer.writerow([ch, f"{p_f:.2f}"])
            
    # Save Bandwidths CSV
    bw_csv = OUT_DIR / "filter_bandwidths.csv"
    with open(bw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Channel", "Effective 3dB Bandwidth (Hz)"])
        for ch, bw in enumerate(effective_bandwidths, 1):
            writer.writerow([ch, f"{bw:.2f}"])

    # =========================================================================
    # Section 5: ENVELOPE EXTRACTION ANALYSIS
    # =========================================================================
    print("\n--- Running Section 5: Envelope Extraction ---")
    with torch.no_grad():
        cutoffs = 50.0 + (1000.0 - 50.0) * torch.sigmoid(p4_model.envelope.w_cutoffs).cpu().numpy()
        
    # Save Effective Cutoff CSV
    cutoff_csv = OUT_DIR / "effective_cutoffs.csv"
    with open(cutoff_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Channel", "Effective Cutoff (Hz)"])
        for ch, c_f in enumerate(cutoffs, 1):
            writer.writerow([ch, f"{c_f:.2f}"])
            
    # Plot smoothing cutoffs
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, 17), cutoffs, marker='s', color=C_P4, label="P4 Learned Cutoffs")
    ax.axhline(400.0, color=C_P2, linestyle="--", label="P2 Fixed (400 Hz)")
    ax.set_xticks(range(1, 17))
    ax.set_xlabel("Channel")
    ax.set_ylabel("Low-Pass Cutoff (Hz)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(OUT_DIR / "effective_cutoffs.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # Section 6: SPEECH INTELLIGIBILITY ANALYSIS
    # =========================================================================
    print("\n--- Running Section 6: Confusion Matrix & Phonetic Accuracy ---")
    conf_matrix = np.zeros((vocab_size + 1, vocab_size + 1))
    
    char2id = {c: i + 1 for i, c in enumerate(chars)}
    
    # Calculate Phoneme-Class Accuracies
    class_correct = {k: 0 for k in PHONETIC_CLASSES}
    class_total = {k: 0 for k in PHONETIC_CLASSES}
    
    # Fricatives detailed tracking
    fricative_correct = {f: 0 for f in FRICATIVES_LIST}
    fricative_total = {f: 0 for f in FRICATIVES_LIST}
    
    for ref, pred in zip(p4_refs, p4_preds):
        align = alignment_pairs(ref, pred)
        for r_c, p_c in align:
            r_id = char2id.get(r_c, 0)
            p_id = char2id.get(p_c, 0)
            conf_matrix[r_id, p_id] += 1
            
            # Map classes
            matched = (r_c == p_c)
            for cls_name, c_list in PHONETIC_CLASSES.items():
                if r_c in c_list:
                    class_total[cls_name] += 1
                    if matched:
                        class_correct[cls_name] += 1
            
            if r_c in FRICATIVES_LIST:
                fricative_total[r_c] += 1
                if matched:
                    fricative_correct[r_c] += 1
                    
    # Save Matrix
    np.save(OUT_DIR / "confusion_matrix.npy", conf_matrix)
    
    # Plot Confusion Matrix
    class_names = list(PHONETIC_CLASSES.keys())
    n_classes = len(class_names)
    class_conf_matrix = np.zeros((n_classes, n_classes))
    char_to_class_idx = {c: i for i, (cls, c_list) in enumerate(PHONETIC_CLASSES.items()) for c in c_list}
    
    for ref, pred in zip(p4_refs, p4_preds):
        align = alignment_pairs(ref, pred)
        for r_c, p_c in align:
            if r_c in char_to_class_idx and p_c in char_to_class_idx:
                class_conf_matrix[char_to_class_idx[r_c], char_to_class_idx[p_c]] += 1
                
    row_sums = class_conf_matrix.sum(axis=1, keepdims=True)
    class_conf_matrix_norm = np.divide(class_conf_matrix, row_sums, out=np.zeros_like(class_conf_matrix), where=row_sums!=0)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(class_conf_matrix_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Reference")
    ax.set_title("Phonetic Class Confusion Matrix (P4)")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    
    # Save Phoneme-level Accuracy CSV
    phoneme_csv = OUT_DIR / "phoneme_accuracy.csv"
    with open(phoneme_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Phonetic Class / Phoneme", "Accuracy (%)", "Total Count"])
        # Class-level
        for cls in PHONETIC_CLASSES:
            acc = (class_correct[cls] / class_total[cls] * 100) if class_total[cls] > 0 else 0.0
            writer.writerow([cls, f"{acc:.2f}", class_total[cls]])
        # Fricatives-level
        for f_c in FRICATIVES_LIST:
            acc = (fricative_correct[f_c] / fricative_total[f_c] * 100) if fricative_total[f_c] > 0 else 0.0
            writer.writerow([f"/{f_c}/ fricative", f"{acc:.2f}", fricative_total[f_c]])
            
    # =========================================================================
    # Section 7: ABLATION STUDIES
    # =========================================================================
    print("\n--- Running Section 7: Component & Channel Ablations ---")
    
    # Create representative subset loader for ablation studies to speed up computation
    random.seed(SEED)
    ablation_samples = random.sample(test_ds.samples, 120) if len(test_ds.samples) > 120 else test_ds.samples
    ablation_ds = TIMITRawDataset([], chars)
    ablation_ds.samples = ablation_samples
    ablation_loader = DataLoader(ablation_ds, batch_size=8, shuffle=False, collate_fn=collate_raw_fn)
    
    # Calculate P4 baseline CER on the ablation subset
    print("Computing baseline P4 CER on channel/component ablation subset...")
    p4_cer_ablation, _, _, _, _ = run_pipeline_eval("P4", p4_model, listener, log_mel_extractor, ablation_loader, device, chars)
    
    ablation_results = {"Full P4": p4_cer_ablation}
    
    # No Learned Gamma (set back to fixed 0.4)
    orig_gammas = p4_model.compression.w_gammas.clone()
    p4_model.compression.w_gammas.data = torch.full_like(orig_gammas, math.log(0.5)) # w = log(0.5) -> gamma = 0.4
    cer_no_gamma, _, _, _, _ = run_pipeline_eval("P4", p4_model, listener, log_mel_extractor, ablation_loader, device, chars)
    ablation_results["No Learned Gamma"] = cer_no_gamma
    p4_model.compression.w_gammas.data = orig_gammas # restore
    
    # No Learned Smoothing (set back to 400Hz)
    orig_cutoffs = p4_model.envelope.w_cutoffs.clone()
    p4_model.envelope.w_cutoffs.data = torch.full_like(orig_cutoffs, math.log((400.0 - 50.0) / (1000.0 - 400.0)))
    cer_no_smooth, _, _, _, _ = run_pipeline_eval("P4", p4_model, listener, log_mel_extractor, ablation_loader, device, chars)
    ablation_results["No Learned Smoothing"] = cer_no_smooth
    p4_model.envelope.w_cutoffs.data = orig_cutoffs # restore
    
    # No Learned Filters
    orig_w_low = p4_model.filterbank.w_low.clone()
    orig_w_high = p4_model.filterbank.w_high.clone()
    
    # Recreate the initial mel-spaced boundaries parameters
    fmin = 100.0
    fmax = 8000.0
    mel_lo = 2595.0 * np.log10(1.0 + fmin / 700.0)
    mel_hi = 2595.0 * np.log10(1.0 + fmax / 700.0)
    mel_pts = np.linspace(mel_lo, mel_hi, 16 + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    p2_f_low = hz_pts[:-2].copy()
    p2_f_high = hz_pts[2:].copy()
    
    def _logit(p):
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))
        
    denom_low = np.clip(fmax - 50.0 - fmin, 1.0, None)
    p_low = (p2_f_low - fmin) / denom_low
    w_low_init = _logit(p_low).astype(np.float32)
    
    denom_high = np.clip(fmax - p2_f_low - 50.0, 1.0, None)
    p_high = (p2_f_high - p2_f_low - 50.0) / denom_high
    w_high_init = _logit(p_high).astype(np.float32)
    
    p4_model.filterbank.w_low.data = torch.tensor(w_low_init, device=device)
    p4_model.filterbank.w_high.data = torch.tensor(w_high_init, device=device)
    
    cer_no_filters, _, _, _, _ = run_pipeline_eval("P4", p4_model, listener, log_mel_extractor, ablation_loader, device, chars)
    ablation_results["No Learned Filters"] = cer_no_filters
    
    # Restore
    p4_model.filterbank.w_low.data = orig_w_low
    p4_model.filterbank.w_high.data = orig_w_high
    
    # Plot Component Ablation
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(ablation_results.keys())
    cers = [ablation_results[k] * 100 for k in labels]
    bars = ax.bar(labels, cers, color=[C_P4, "#D32F2F", "#D32F2F", "#D32F2F"])
    ax.set_ylabel("CER (%)")
    ax.set_title("Component Ablation Study")
    ax.set_ylim(0, max(cers) * 1.2)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 1, f'{h:.1f}%', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    fig.savefig(OUT_DIR / "component_ablation.png", dpi=150)
    plt.close(fig)
    
    # Channel Ablation Study
    channel_cers = []
    
    def run_eval_channel_ablated(channel_idx):
        total_cer_e, total_cer_n = 0, 0
        with torch.no_grad():
            for batch in ablation_loader:
                ys, _, y_lens, _, sentences, _ = batch
                ys = ys.to(device)
                
                filtered = p4_model.filterbank(ys)
                env = p4_model.envelope(filtered)
                comp = p4_model.compression(env)
                
                # Zero out channel
                comp[:, channel_idx, :] = 0.0
                
                comp_squared = comp ** 2
                avg_squared = torch.nn.functional.avg_pool1d(comp_squared, kernel_size=p4_model.hop_length, stride=p4_model.hop_length)
                electrodogram = torch.sqrt(torch.clamp(avg_squared, min=1e-10))
                upsampled_env = torch.nn.functional.interpolate(electrodogram, size=ys.shape[1], mode='linear', align_corners=True)
                if ys.shape[1] > p4_model.fixed_carriers.shape[-1]:
                    carriers = p4_model.get_carriers(ys.shape[1], ys.device).expand(ys.shape[0], p4_model.n_channels, ys.shape[1])
                else:
                    carriers = p4_model.fixed_carriers[:, :, :ys.shape[1]].to(ys.device).expand(ys.shape[0], p4_model.n_channels, ys.shape[1])
                modulated = upsampled_env * carriers
                resynthesized = modulated.sum(dim=1)
                rms_orig = torch.sqrt(torch.mean(ys ** 2, dim=-1, keepdim=True) + 1e-10)
                rms_resyn = torch.sqrt(torch.mean(resynthesized ** 2, dim=-1, keepdim=True) + 1e-10)
                vocoded = resynthesized * (rms_orig / rms_resyn)
                
                log_mel_orig = log_mel_extractor(ys)
                log_mel_voc = log_mel_extractor(vocoded)
                t_len = min(log_mel_orig.shape[-1], log_mel_voc.shape[-1])
                feat_orig = log_mel_orig[:, :, :t_len].transpose(1, 2)
                feat_voc = log_mel_voc[:, :, :t_len].transpose(1, 2)
                features = torch.stack([feat_orig, feat_voc], dim=2)
                
                logits = listener(features)
                feat_lens = [min(t_len, 1 + int(l.item()) // 160) for l in y_lens]
                decoded = greedy_decode_batch(logits, lengths=feat_lens, blank_id=0)
                
                for pred_ids, ref_text in zip(decoded, sentences):
                    pred_text = ids_to_text(pred_ids, chars)
                    cer_e, cer_n = compute_cer_str(pred_text, ref_text)
                    total_cer_e += cer_e
                    total_cer_n += cer_n
        return total_cer_e / max(total_cer_n, 1)

    for c_idx in tqdm(range(16), desc="Ablating Channels"):
        c_cer = run_eval_channel_ablated(c_idx)
        channel_cers.append((c_cer - p4_cer_ablation) * 100) # absolute CER increase in %
        
    # Plot Channel Importance
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(1, 17), channel_cers, color="#D97706")
    ax.set_xlabel("Removed Channel Number")
    ax.set_ylabel("CER Increase (%)")
    ax.set_title("Channel Importance (Channel Ablation)")
    ax.set_xticks(range(1, 17))
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "channel_ablation.png", dpi=150)
    plt.close(fig)
    
    # Save channel ablation CSV
    chan_ab_csv = OUT_DIR / "channel_ablation.csv"
    with open(chan_ab_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Removed Channel", "CER Increase (%)"])
        for ch, increase in enumerate(channel_cers, 1):
            writer.writerow([ch, f"{increase:.2f}"])
            
    print("\n[SUCCESS] Entire Evaluation Framework Completed. Results saved to results/p4_new/")

if __name__ == "__main__":
    main()
