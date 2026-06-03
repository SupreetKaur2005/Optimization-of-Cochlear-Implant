import numpy as np
import torch
import torchaudio.functional as TAF
from scipy.signal import butter, sosfiltfilt

def sosfilt_pytorch(x, sos):
    # x: (B, L)
    # sos: (N, 6)
    for i in range(sos.shape[0]):
        b = torch.tensor(sos[i, :3], dtype=x.dtype, device=x.device)
        a = torch.tensor(sos[i, 3:], dtype=x.dtype, device=x.device)
        x = TAF.lfilter(x, a, b)
    return x

def sosfiltfilt_pytorch(x, sos):
    # x: (B, L)
    # We do a simple forward-backward filter
    # To match scipy's padding exactly, scipy uses odd extension padding
    # Let's see if simple padding or no padding is close enough for speech signal length
    
    # 1. Forward
    y = sosfilt_pytorch(x, sos)
    # 2. Reverse
    y_rev = torch.flip(y, dims=[-1])
    # 3. Backward
    y_rev = sosfilt_pytorch(y_rev, sos)
    # 4. Reverse back
    y_final = torch.flip(y_rev, dims=[-1])
    return y_final

def main():
    # Test on a random signal
    np.random.seed(42)
    L = 16000
    x_np = np.random.randn(L).astype(np.float32)
    x_pt = torch.tensor(x_np).unsqueeze(0) # (1, L)
    
    # Define a Butter filter
    sos = butter(4, [100 / 8000, 1000 / 8000], btype="bandpass", output="sos")
    
    # Scipy filtfilt
    y_np = sosfiltfilt(sos, x_np)
    
    # PyTorch filtfilt
    y_pt = sosfiltfilt_pytorch(x_pt, sos).squeeze(0).numpy()
    
    mae = np.mean(np.abs(y_np - y_pt))
    print(f"MAE between scipy and PyTorch sosfiltfilt: {mae:.6f}")
    
if __name__ == "__main__":
    main()
