import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import warnings
warnings.filterwarnings("ignore")

import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, SWALR
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")   # save to file without needing a display
import matplotlib.pyplot as plt
from pathlib import Path

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False


# ── File loader (pure Python — no TF) ────────────────────────────────────────
def list_npz_files(folder: str):
    return sorted(str(p) for p in Path(folder).rglob("*.npz"))


def char_vocab():
    return list("abcdefghijklmnopqrstuvwxyz' .")

ALLOWED_CHARS = set("abcdefghijklmnopqrstuvwxyz '")

def normalize_text(text: str) -> str:
    return "".join(c for c in text.lower() if c in ALLOWED_CHARS)


# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
NPZ_DIR       = "processed-p1/timit/train"
FEATURE_KEY   = "both"    # "log_mel", "electrodogram", or "both"
BATCH_SIZE    = 16
EPOCHS        = 120
LR            = 1e-3
VAL_SPLIT     = 0.1
CNN_CHANNELS  = (32, 64, 128)
LSTM_HIDDEN   = 384          # increased from 256 (#7)
LSTM_LAYERS   = 3            # increased from 2   (#7)
DROPOUT       = 0.35         # reduced from 0.4   (#7)
CLIP_NORM     = 3.0          # reduced from 5.0   (#7)
PATIENCE      = 12
WEIGHT_DECAY  = 5e-5         # reduced from 1e-4  (#7)
WARMUP_EPOCHS = 5
SWA_START     = 90           # activate SWA at epoch 90 (~75% through) (#6)
SWA_LR        = 1e-4

# SpecAugment
FREQ_MASK_F   = 20
TIME_MASK_T   = 30
NUM_MASKS     = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────────────────────────────────────
# SPEC AUGMENT
# ──────────────────────────────────────────────────────────────────────────────
def spec_augment(mel: torch.Tensor, freq_mask_f: int,
                  time_mask_t: int, num_masks: int = 2) -> torch.Tensor:
    if mel.ndim == 2:
        T, F = mel.shape
        mel  = mel.clone()
        for _ in range(num_masks):
            f  = random.randint(0, freq_mask_f)
            f0 = random.randint(0, max(F - f, 0))
            mel[:, f0:f0 + f] = 0.0
        for _ in range(num_masks):
            t  = random.randint(0, min(time_mask_t, T - 1))
            t0 = random.randint(0, max(T - t, 0))
            mel[t0:t0 + t, :] = 0.0
    else:
        # 3D tensor: (T, C, F)
        T, C, F = mel.shape
        mel  = mel.clone()
        for _ in range(num_masks):
            f  = random.randint(0, freq_mask_f)
            f0 = random.randint(0, max(F - f, 0))
            mel[:, :, f0:f0 + f] = 0.0
        for _ in range(num_masks):
            t  = random.randint(0, min(time_mask_t, T - 1))
            t0 = random.randint(0, max(T - t, 0))
            mel[t0:t0 + t, :, :] = 0.0
    return mel


# ──────────────────────────────────────────────────────────────────────────────
# WEIGHT INITIALISATION
# ──────────────────────────────────────────────────────────────────────────────
def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LSTM):
        for name, param in m.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.fill_(0)


# ──────────────────────────────────────────────────────────────────────────────
# CER METRIC (#8)
# ──────────────────────────────────────────────────────────────────────────────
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


def compute_cer(logits_batch, labels_batch, label_lens, blank_id=0):
    """
    Character Error Rate over a batch.
    logits_batch : (B, T, V+1)
    labels_batch : (B, U_max)
    label_lens   : (B,)
    """
    preds = torch.argmax(logits_batch, dim=-1).cpu().tolist()
    total_edits, total_chars = 0, 0

    for pred_seq, ref_seq, ref_len in zip(preds, labels_batch.cpu().tolist(),
                                           label_lens.cpu().tolist()):
        decoded = []
        prev = None
        for p in pred_seq:
            if p != prev and p != blank_id:
                decoded.append(p)
            prev = p

        reference = ref_seq[:ref_len]
        total_edits += levenshtein(decoded, reference)
        total_chars += max(ref_len, 1)

    return total_edits / total_chars


# ──────────────────────────────────────────────────────────────────────────────
# DATASET
# ──────────────────────────────────────────────────────────────────────────────
class TIMITDataset(Dataset):
    def __init__(self, paths, chars, feature_key="log_mel"):
        self.paths       = paths
        self.char2id     = {c: i + 1 for i, c in enumerate(chars)}
        self.feature_key = feature_key

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        data     = np.load(self.paths[idx], allow_pickle=True)
        if self.feature_key == "both":
            log_mel = data["log_mel"].astype(np.float32)         # (80, T)
            elec    = data["electrodogram"].astype(np.float32)   # (80, T)
            t_len   = min(log_mel.shape[1], elec.shape[1])
            log_mel = log_mel[:, :t_len]
            elec    = elec[:, :t_len]
            feat    = np.stack([log_mel, elec], axis=0)          # (2, 80, T)
            feat    = feat.transpose(2, 0, 1)                    # (T, 2, 80)
        else:
            feat     = data[self.feature_key].astype(np.float32).T          # (T, C)
        raw      = str(data["transcript"])
        tokens   = raw.strip().split()
        sentence = normalize_text(" ".join(tokens[2:]) if len(tokens) > 2 else raw)
        label    = [self.char2id[c] for c in sentence if c in self.char2id]
        return (torch.tensor(feat, dtype=torch.float32),
                torch.tensor(label,   dtype=torch.long))


def collate_fn(batch):
    mels, labels = zip(*batch)
    mel_lens     = torch.tensor([m.shape[0] for m in mels],   dtype=torch.long)
    label_lens   = torch.tensor([l.shape[0] for l in labels], dtype=torch.long)
    mels_pad     = pad_sequence(mels,   batch_first=True)
    labels_pad   = pad_sequence(labels, batch_first=True)
    return mels_pad, labels_pad, mel_lens, label_lens


# ──────────────────────────────────────────────────────────────────────────────
# MODEL — with LayerNorm after LSTM (#2)
# ──────────────────────────────────────────────────────────────────────────────
class CNNBiLSTMCTC(nn.Module):
    def __init__(self, n_mels=80, vocab_size=29,
                 cnn_channels=(32, 64, 128),
                 lstm_hidden=384, lstm_layers=3, dropout=0.35,
                 in_channels=1):
        super().__init__()

        # CNN feature extractor — frequency-only pooling keeps T intact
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

        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=self.flat_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # #2 LayerNorm after LSTM — stabilises activations, improves convergence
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
        x, _ = self.lstm(x)                                       # (B, T, 2H)
        x = self.lstm_norm(x)                                     # #2 normalise
        return self.fc(x)                                         # (B, T, V+1)


# ──────────────────────────────────────────────────────────────────────────────
# TRAINING / VALIDATION EPOCH
# ──────────────────────────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, scaler, train=True):
    model.train() if train else model.eval()
    total_loss, total_cer, n_batches = 0.0, 0.0, 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        pbar = tqdm(loader, desc="Train" if train else "Val ", leave=False)
        for mels, labels, mel_lens, label_lens in pbar:

            if train:
                # Limit frequency masking to a fraction of the actual channel dimension
                if mels[0].ndim == 2:
                    T, F = mels[0].shape
                else:
                    T, C, F = mels[0].shape
                f_mask = min(FREQ_MASK_F, max(1, F // 4))
                mels = torch.stack([
                    spec_augment(mels[i], f_mask, TIME_MASK_T, NUM_MASKS)
                    for i in range(mels.shape[0])
                ])

            mels   = mels.to(DEVICE)
            labels = labels.to(DEVICE)

            with autocast(enabled=(scaler is not None)):
                logits      = model(mels)
                log_probs   = torch.nn.functional.log_softmax(logits, dim=-1)
                log_probs   = log_probs.permute(1, 0, 2)
                labels_flat = labels.view(-1)
                labels_flat = labels_flat[labels_flat != 0]
                loss        = criterion(log_probs, labels_flat, mel_lens, label_lens)

            if train:
                optimizer.zero_grad()
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                    optimizer.step()

            # #8 CER on validation only
            if not train:
                total_cer += compute_cer(logits.detach(), labels, label_lens)

            total_loss += loss.item()
            n_batches  += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        pbar.close()

    avg_loss = total_loss / max(n_batches, 1)
    avg_cer  = total_cer  / max(n_batches, 1) if not train else None
    return avg_loss, avg_cer


# ──────────────────────────────────────────────────────────────────────────────
# LOSS GRAPH
# ──────────────────────────────────────────────────────────────────────────────
def save_loss_graph(train_losses, val_losses, val_cers,
                    save_path="checkpoints/loss_curve.png"):
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    fig.suptitle("Training Progress — CNN + BiLSTM + CTC", fontsize=13)

    ax1.plot(epochs, train_losses, label="Train Loss", color="steelblue",  linewidth=1.5)
    ax1.plot(epochs, val_losses,   label="Val Loss",   color="darkorange", linewidth=1.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CTC Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_title("CTC Loss")

    ax2.plot(epochs, val_cers, label="Val CER", color="crimson", linewidth=1.5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("CER (lower = better)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.set_title("Character Error Rate (Validation)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Loss graph saved -> {save_path}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU   : {torch.cuda.get_device_name(0)}")

    # ── Data ──────────────────────────────────────────────────────────────────
    paths = list_npz_files(NPZ_DIR)
    if not paths:
        raise RuntimeError(f"No NPZ files found in: {NPZ_DIR}")

    random.shuffle(paths)
    split        = int((1 - VAL_SPLIT) * len(paths))
    train_paths  = paths[:split]
    val_paths    = paths[split:]
    print(f"Train: {len(train_paths)} | Val: {len(val_paths)}")

    chars = char_vocab()
    print(f"Vocab size: {len(chars)} chars + 1 blank = {len(chars)+1}")

    train_ds = TIMITDataset(train_paths, chars, feature_key=FEATURE_KEY)
    val_ds   = TIMITDataset(val_paths,   chars, feature_key=FEATURE_KEY)

    g = torch.Generator()
    g.manual_seed(SEED)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  collate_fn=collate_fn,
                              num_workers=0, pin_memory=True, generator=g)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=0, pin_memory=True)

    # ── Auto-detect input feature dimension ───────────────────────────────────
    first_data = np.load(paths[0], allow_pickle=True)
    if FEATURE_KEY == "both":
        n_features = first_data["log_mel"].shape[0]
        in_channels = 2
    else:
        if FEATURE_KEY not in first_data:
            raise KeyError(f"Feature key '{FEATURE_KEY}' not found in first file {paths[0]}")
        n_features = first_data[FEATURE_KEY].shape[0]
        in_channels = 1
    print(f"Auto-detected: in_channels = {in_channels}, height (n_mels) = {n_features}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = CNNBiLSTMCTC(
        n_mels=n_features,
        vocab_size=len(chars),
        cnn_channels=CNN_CHANNELS,
        lstm_hidden=LSTM_HIDDEN,
        lstm_layers=LSTM_LAYERS,
        dropout=DROPOUT,
        in_channels=in_channels,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    model.apply(init_weights)
    print("Applied Kaiming/Orthogonal weight initialisation")

    # ── Loss, optimiser, schedulers ───────────────────────────────────────────
    criterion = nn.CTCLoss(blank=0, zero_infinity=True).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=WARMUP_EPOCHS
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6
    )
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[WARMUP_EPOCHS]
    )

    # #6 SWA
    swa_model     = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR)
    swa_active    = False

    scaler = GradScaler() if DEVICE.type == "cuda" else None
    if scaler:
        print("Mixed precision (FP16) enabled")

    # ── Resume ────────────────────────────────────────────────────────────────
    os.makedirs("checkpoints", exist_ok=True)
    best_val_loss     = float("inf")
    epochs_no_improve = 0

    if os.path.exists("checkpoints/asr_ctc_best.pt"):
        try:
            model.load_state_dict(torch.load("checkpoints/asr_ctc_best.pt",
                                              map_location=DEVICE))
            print("Resumed from checkpoints/asr_ctc_best.pt")
        except Exception as e:
            print(f"Could not load checkpoint: {e}")
            print("Starting training from scratch instead.")

    # ── History ───────────────────────────────────────────────────────────────
    train_losses, val_losses, val_cers = [], [], []

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(1, EPOCHS + 1):

        if epoch >= SWA_START and not swa_active:
            print(f"  SWA activated at epoch {epoch}")
            swa_active = True

        train_loss, _       = run_epoch(model, train_loader, criterion,
                                         optimizer, scaler, train=True)
        val_loss,   val_cer = run_epoch(model, val_loader,   criterion,
                                         optimizer, scaler, train=False)

        if swa_active:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_cers.append(val_cer)

        print(f"Epoch {epoch:3d}/{EPOCHS}  "
              f"train_loss: {train_loss:.4f}  val_loss: {val_loss:.4f}  "
              f"val_CER: {val_cer:.4f}  lr: {current_lr:.2e}")

        if not swa_active:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                torch.save(model.state_dict(), "checkpoints/asr_ctc_best.pt")
                print(f"  [SAVED] Saved best model (val_loss={val_loss:.4f}  CER={val_cer:.4f})")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= PATIENCE:
                    print(f"Early stopping at epoch {epoch}")
                    break

        # Save graph every 10 epochs
        if epoch % 10 == 0:
            save_loss_graph(train_losses, val_losses, val_cers)

    # ── SWA finalise ──────────────────────────────────────────────────────────
    if swa_active:
        print("\nUpdating SWA batch norm statistics...")
        torch.optim.swa_utils.update_bn(train_loader, swa_model, device=DEVICE)
        torch.save(swa_model.module.state_dict(), "checkpoints/asr_ctc_swa.pt")
        print("SWA model saved -> checkpoints/asr_ctc_swa.pt")

    save_loss_graph(train_losses, val_losses, val_cers)
    print(f"\nTraining complete.")
    print(f"  Best standard model : checkpoints/asr_ctc_best.pt")
    if swa_active:
        print(f"  SWA model (better)  : checkpoints/asr_ctc_swa.pt")


if __name__ == "__main__":
    main()