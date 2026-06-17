import os
import sys
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))

from p4_processing import (
    P4Model, CNNBiLSTMCTC, TIMITRawDataset, char_vocab,
    collate_raw_fn, DifferentiableLogMel, greedy_decode_batch,
    ids_to_text, compute_cer_str, compute_wer
)
import p2_processing
from p3_processing import BEST_CONFIG as P3_CONFIG
from scipy.signal import butter

def resynthesize_noise_vocoder_pytorch(y, cfg, sos_list_np, sos_lp_np, device):
    B, L = y.shape
    dtype = y.dtype
    y_pe = torch.zeros_like(y)
    y_pe[:, 0] = y[:, 0]
    y_pe[:, 1:] = y[:, 1:] - cfg["pre_emph_alpha"] * y[:, :-1]
    
    import numpy as np
    rng = np.random.default_rng(42)
    noise_np = rng.normal(0.0, 1.0, size=(1, L)).astype(np.float32)
    noise = torch.tensor(noise_np, dtype=dtype, device=device).expand(B, L)
    
    resynthesized = torch.zeros_like(y_pe)
    sos_lp = torch.tensor(sos_lp_np, dtype=dtype, device=device)
    
    # Simple PyTorch SOS filtering forward-backward
    def sosfilt_pytorch(x, sos):
        import torchaudio.functional as TAF
        for i in range(sos.shape[0]):
            b = sos[i, :3]
            a = sos[i, 3:]
            x = TAF.lfilter(x, a, b)
        return x

    def sosfiltfilt_pytorch(x, sos):
        y = sosfilt_pytorch(x, sos)
        y_rev = torch.flip(y, dims=[-1])
        y_rev = sosfilt_pytorch(y_rev, sos)
        return torch.flip(y_rev, dims=[-1])

    for k, sos_bp_np in enumerate(sos_list_np):
        sos_bp = torch.tensor(sos_bp_np, dtype=dtype, device=device)
        ch_signal = sosfiltfilt_pytorch(y_pe, sos_bp)
        rectified = torch.abs(ch_signal)
        env = sosfiltfilt_pytorch(rectified, sos_lp)
        env = torch.clamp(env, min=0.0)
        
        env_max = env.max(dim=-1, keepdim=True).values
        compressed = torch.where(env_max > 1e-10, env / (env_max + 1e-10), env)
        compressed = torch.pow(compressed, cfg["gamma"])
        
        noise_ch = sosfiltfilt_pytorch(noise, sos_bp)
        resynthesized += noise_ch * compressed
        
    rms_orig = torch.sqrt(torch.mean(y ** 2, dim=-1, keepdim=True) + 1e-10)
    rms_resyn = torch.sqrt(torch.mean(resynthesized ** 2, dim=-1, keepdim=True) + 1e-10)
    resynthesized = resynthesized * (rms_orig / rms_resyn)
    return resynthesized

def run_pipeline_eval(model_mode, p4_model, listener, log_mel_extractor, dataloader, device, chars):
    total_cer_e, total_cer_n = 0, 0
    total_wer_e, total_wer_n = 0, 0
    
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
            
            if model_mode == "P4":
                vocoded, _ = p4_model(ys_dev, y_lens)
            elif model_mode == "P3":
                vocoded = resynthesize_noise_vocoder_pytorch(ys_dev, P3_CONFIG, sos_list_np, sos_lp_np, device)
            else:
                vocoded = resynthesize_noise_vocoder_pytorch(ys_dev, p2_processing.CONFIG, sos_list_np, sos_lp_np, device)
            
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
                
    final_cer = total_cer_e / max(total_cer_n, 1)
    final_wer = total_wer_e / max(total_wer_n, 1)
    return final_cer, final_wer

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    test_dir = Path("TIMIT") / "TEST"
    test_paths = sorted(list(set(test_dir.rglob("*.WAV")) | set(test_dir.rglob("*.wav"))))
    print(f"Total test paths: {len(test_paths)}")
    
    chars = char_vocab()
    test_ds = TIMITRawDataset(test_paths, chars)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate_raw_fn)
    
    checkpoint_listener = "checkpoints/asr_ctc_best.pt"
    checkpoint_p4 = "checkpoints/p4_model_p4p_filterbank.pt"
    
    state = torch.load(checkpoint_listener, map_location=device, weights_only=True)
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    vocab_size = state["fc.weight"].shape[0] - 1
    listener = CNNBiLSTMCTC(n_mels=80, vocab_size=vocab_size, in_channels=2).to(device)
    listener.load_state_dict(state)
    listener.eval()
    
    p4_model = P4Model(n_channels=16, fmin=100.0, fmax=8000.0, sr=16000.0).to(device)
    p4_model.load_state_dict(torch.load(checkpoint_p4, map_location=device))
    p4_model.eval()
    
    log_mel_extractor = DifferentiableLogMel(sr=16000, n_mels=80).to(device)
    
    print("Evaluating P2...")
    p2_cer, p2_wer = run_pipeline_eval("P2", p4_model, listener, log_mel_extractor, test_loader, device, chars)
    print(f"P2 CER: {p2_cer*100:.2f}%, WER: {p2_wer*100:.2f}%")
    
    print("Evaluating P3...")
    p3_cer, p3_wer = run_pipeline_eval("P3", p4_model, listener, log_mel_extractor, test_loader, device, chars)
    print(f"P3 CER: {p3_cer*100:.2f}%, WER: {p3_wer*100:.2f}%")
    
    print("Evaluating P4...")
    p4_cer, p4_wer = run_pipeline_eval("P4", p4_model, listener, log_mel_extractor, test_loader, device, chars)
    print(f"P4 CER: {p4_cer*100:.2f}%, WER: {p4_wer*100:.2f}%")

if __name__ == "__main__":
    main()
