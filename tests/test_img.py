# import numpy as np
# import matplotlib.pyplot as plt
# import librosa.display

# data    = np.load("processed-p1/timit/test/DR1_FAKS0_SA1.npz", allow_pickle=True)
# log_mel = data["log_mel"]

# plt.figure(figsize=(10, 4))
# librosa.display.specshow(log_mel, x_axis="time", y_axis="mel")
# plt.colorbar()
# plt.savefig("DR1_FAKS0_SA1.png", dpi=150)
# plt.close()

# #!/usr/bin/env python3
# """
# TIMIT NPZ File Inspector
# Hardcoded path: DR1_FAKS0_SA1.npz
# """

# import numpy as np
# import sys

# def inspect_npz():
#     # HARDCODED PATH - Change this to point to your file
#     filepath = "processed-p1/timit/train/DR1_FCJF0_SA1.npz"
    
#     print("=" * 80)
#     print("TIMIT NPZ File Inspector")
#     print("=" * 80) 
#     print(f"\nFile: {filepath}\n")
    
#     try:
#         data = np.load(filepath, allow_pickle=True)
        
#         print(f"Number of arrays: {len(data.files)}\n")
#         print("-" * 80)
        
#         for i, array_name in enumerate(data.files, 1):
#             array = data[array_name]
            
#             print(f"\n[{i}] Array: '{array_name}'")
#             print(f"    Shape: {array.shape}")
#             print(f"    Type: {array.dtype}")
#             print(f"    Elements: {array.size:,}")
#             print(f"    Memory: {array.nbytes / 1024:.2f} KB")
            
#             if array.size > 0:
#                 if np.issubdtype(array.dtype, np.number):
#                     print(f"    Min: {array.min():.6f}")
#                     print(f"    Max: {array.max():.6f}")
#                     print(f"    Mean: {array.mean():.6f}")
#                     print(f"    Std: {array.std():.6f}")
                    
#                     if array.ndim == 1:
#                         n = min(10, len(array))
#                         print(f"    First {n} values:")
#                         print(f"      {array[:n]}")
#                     elif array.ndim == 2:
#                         print(f"    First row (10 vals):")
#                         print(f"      {array[0, :min(10, array.shape[1])]}")
#                         if array.shape[0] > 1:
#                             print(f"    Last row (10 vals):")
#                             print(f"      {array[-1, :min(10, array.shape[1])]}")
#                 else:
#                     if array.ndim == 0:
#                         print(f"    Value: {array.item()}")
#                     elif array.ndim == 1:
#                         for j, item in enumerate(array[:min(5, len(array))]):
#                             print(f"      [{j}]: {item}")
        
#         print("\n" + "=" * 80)
#         print("Summary:")
#         print(f"  Arrays: {', '.join(data.files)}")
        
#         print("\nInterpretation:")
#         for name in data.files:
#             if 'audio' in name.lower() or 'waveform' in name.lower():
#                 print(f"  • '{name}' = Raw audio signal")
#             elif 'mfcc' in name.lower() or 'feature' in name.lower():
#                 print(f"  • '{name}' = Audio features (MFCCs)")
#             elif 'phoneme' in name.lower() or 'label' in name.lower():
#                 print(f"  • '{name}' = Phoneme labels")
#             elif 'text' in name.lower():
#                 print(f"  • '{name}' = Sentence text")
#             elif 'sr' in name.lower() or 'rate' in name.lower():
#                 print(f"  • '{name}' = Sample rate (Hz)")
        
#         print("=" * 80)
#         data.close()
        
#     except Exception as e:
#         print(f"ERROR: {e}")
#         return 1
    
#     return 0

# if __name__ == "__main__":
#     sys.exit(inspect_npz())

#!/usr/bin/env python3


#!/usr/bin/env python3
"""
Complete Log-Mel Spectrogram Visualization for CNN Input
Shows normalized data ready for neural network training
"""

import numpy as np
import matplotlib.pyplot as plt
import os

def visualize_log_mel(npz_path='processed-p1/timit/train/DR1_FCJF0_SA1.npz'):
    """
    Visualize log-mel spectrogram as CNN input
    
    Args:
        npz_path: Path to the .npz file containing log_mel and transcript
    
    Returns:
        tuple: (log_mel, input_pytorch, input_tensorflow)
    """
    
    # Verify file exists
    if not os.path.exists(npz_path):
        print(f"ERROR: File not found: {npz_path}")
        print("Please update the path to your .npz file")
        return None, None, None
    
    # Load data
    print("="*60)
    print("LOG-MEL SPECTROGRAM VISUALIZATION")
    print("="*60)
    print(f"\nLoading: {npz_path}")
    
    try:
        data = np.load(npz_path, allow_pickle=True)
        log_mel = data['log_mel']  # Shape: (80, 293) - ALREADY NORMALIZED
        transcript = data['transcript']
    except Exception as e:
        print(f"ERROR loading file: {e}")
        return None, None, None
    
    # Display data information
    print(f"\n{'─'*60}")
    print("DATA INFORMATION")
    print(f"{'─'*60}")
    print(f"Original shape:  {log_mel.shape}")
    print(f"Data type:       {log_mel.dtype}")
    print(f"Transcript:      {transcript}")
    
    print(f"\n{'─'*60}")
    print("STATISTICS (Normalized Data)")
    print(f"{'─'*60}")
    print(f"Min value:       {log_mel.min():.6f}")
    print(f"Max value:       {log_mel.max():.6f}")
    print(f"Mean:            {log_mel.mean():.6f} (should be ≈ 0)")
    print(f"Std deviation:   {log_mel.std():.6f} (should be ≈ 1)")
    
    # Prepare CNN input formats
    input_pytorch = log_mel[np.newaxis, :, :]       # (1, 80, 293) - Channels first
    input_tensorflow = log_mel[:, :, np.newaxis]    # (80, 293, 1) - Channels last
    
    print(f"\n{'─'*60}")
    print("CNN INPUT SHAPES")
    print(f"{'─'*60}")
    print(f"PyTorch (C, H, W):    {input_pytorch.shape}")
    print(f"  └─ Channels: {input_pytorch.shape[0]}")
    print(f"  └─ Height:   {input_pytorch.shape[1]} (mel bins)")
    print(f"  └─ Width:    {input_pytorch.shape[2]} (time frames)")
    print(f"\nTensorFlow (H, W, C): {input_tensorflow.shape}")
    print(f"  └─ Height:   {input_tensorflow.shape[0]} (mel bins)")
    print(f"  └─ Width:    {input_tensorflow.shape[1]} (time frames)")
    print(f"  └─ Channels: {input_tensorflow.shape[2]}")
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(18, 11))
    
    # ============================================
    # 1. Original Log-Mel Spectrogram
    # ============================================
    ax1 = plt.subplot(2, 3, 1)
    im1 = ax1.imshow(log_mel, aspect='auto', origin='lower', cmap='viridis', 
                     interpolation='nearest')
    ax1.set_title('Original Log-Mel Spectrogram\n(80, 293) - Normalized', 
                  fontweight='bold', fontsize=12)
    ax1.set_xlabel('Time Frames →', fontsize=10)
    ax1.set_ylabel('← Mel Frequency Bins', fontsize=10)
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Normalized Value', fontsize=9)
    ax1.grid(False)
    
    # ============================================
    # 2. PyTorch Format (Channels First)
    # ============================================
    ax2 = plt.subplot(2, 3, 2)
    im2 = ax2.imshow(input_pytorch[0], aspect='auto', origin='lower', cmap='plasma',
                     interpolation='nearest')
    ax2.set_title('PyTorch Format\n(1, 80, 293) - Channel First', 
                  fontweight='bold', fontsize=12)
    ax2.set_xlabel('Width (Time) →', fontsize=10)
    ax2.set_ylabel('← Height (Frequency)', fontsize=10)
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label('Channel 0', fontsize=9)
    ax2.grid(False)
    
    # ============================================
    # 3. TensorFlow Format (Channels Last)
    # ============================================
    ax3 = plt.subplot(2, 3, 3)
    im3 = ax3.imshow(input_tensorflow[:, :, 0], aspect='auto', origin='lower', 
                     cmap='inferno', interpolation='nearest')
    ax3.set_title('TensorFlow Format\n(80, 293, 1) - Channel Last', 
                  fontweight='bold', fontsize=12)
    ax3.set_xlabel('Width (Time) →', fontsize=10)
    ax3.set_ylabel('← Height (Frequency)', fontsize=10)
    cbar3 = plt.colorbar(im3, ax=ax3)
    cbar3.set_label('Channel 0', fontsize=9)
    ax3.grid(False)
    
    # ============================================
    # 4. Time Evolution (Horizontal Slice)
    # ============================================
    ax4 = plt.subplot(2, 3, 4)
    mid_freq = 40  # Middle frequency bin
    ax4.plot(log_mel[mid_freq, :], 'b-', linewidth=2, label=f'Mel Bin {mid_freq}')
    ax4.set_title(f'Time Evolution at Mel Bin {mid_freq}\n(Horizontal Slice)', 
                  fontweight='bold', fontsize=11)
    ax4.set_xlabel('Time Frame', fontsize=10)
    ax4.set_ylabel('Normalized Value', fontsize=10)
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.axhline(0, color='r', linestyle='--', linewidth=1.5, alpha=0.7, label='Mean (0)')
    ax4.axhline(1, color='orange', linestyle=':', linewidth=1, alpha=0.5, label='+1 Std')
    ax4.axhline(-1, color='orange', linestyle=':', linewidth=1, alpha=0.5, label='-1 Std')
    ax4.legend(fontsize=8, loc='upper right')
    ax4.set_ylim([log_mel.min() - 0.5, log_mel.max() + 0.5])
    
    # ============================================
    # 5. Frequency Spectrum (Vertical Slice)
    # ============================================
    ax5 = plt.subplot(2, 3, 5)
    mid_time = 146  # Middle time frame
    ax5.plot(log_mel[:, mid_time], 'g-', linewidth=2, label=f'Time Frame {mid_time}')
    ax5.set_title(f'Frequency Spectrum at Time Frame {mid_time}\n(Vertical Slice)', 
                  fontweight='bold', fontsize=11)
    ax5.set_xlabel('Mel Frequency Bin', fontsize=10)
    ax5.set_ylabel('Normalized Value', fontsize=10)
    ax5.grid(True, alpha=0.3, linestyle='--')
    ax5.axhline(0, color='r', linestyle='--', linewidth=1.5, alpha=0.7, label='Mean (0)')
    ax5.axhline(1, color='orange', linestyle=':', linewidth=1, alpha=0.5, label='+1 Std')
    ax5.axhline(-1, color='orange', linestyle=':', linewidth=1, alpha=0.5, label='-1 Std')
    ax5.legend(fontsize=8, loc='upper right')
    ax5.set_ylim([log_mel.min() - 0.5, log_mel.max() + 0.5])
    
    # ============================================
    # 6. Information Panel
    # ============================================
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    info = f"""
    SHAPE TRANSFORMATIONS
    {'='*40}
    
    Original:  (80, 293)
    ├─ 80 mel frequency bins (0-7999 Hz)
    └─ 293 time frames (~3 seconds audio)
    
    PyTorch (C, H, W):   (1, 80, 293)
    ├─ 1 channel (grayscale image)
    ├─ 80 height (frequency axis)
    └─ 293 width (time axis)
    
    TensorFlow (H, W, C): (80, 293, 1)
    ├─ 80 height (frequency axis)
    ├─ 293 width (time axis)
    └─ 1 channel (grayscale image)
    
    NORMALIZATION STATUS
    {'='*40}
    ✓ Data is ALREADY NORMALIZED
    ✓ Mean:  {log_mel.mean():7.4f} ≈ 0
    ✓ Std:   {log_mel.std():7.4f} ≈ 1
    ✓ Ready for CNN training!
    
    STATISTICS
    {'='*40}
    Min:   {log_mel.min():7.4f}
    Max:   {log_mel.max():7.4f}
    Range: {log_mel.max() - log_mel.min():7.4f}
    
    HOW CNN INTERPRETS THIS
    {'='*40}
    ✓ Treats as grayscale image
    ✓ Frequency = vertical axis
    ✓ Time = horizontal axis
    ✓ Convolutional kernels slide 
      over both time & frequency
    ✓ Captures local patterns in
      time-frequency domain
    
    USAGE IN CODE
    {'='*40}
    # PyTorch
    x = log_mel[None, :, :]  
    # Shape: (1, 80, 293)
    
    # TensorFlow/Keras
    x = log_mel[:, :, None]
    # Shape: (80, 293, 1)
    """
    
    ax6.text(0.05, 0.95, info, transform=ax6.transAxes,
             fontsize=9, verticalalignment='top', 
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.6,
                      edgecolor='navy', linewidth=1.5))
    
    # ============================================
    # Overall Figure Title
    # ============================================
    fig.suptitle('Log-Mel Spectrogram Visualization for CNN Input\n' + 
                 f'File: {os.path.basename(npz_path)}', 
                 fontsize=15, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save figure
    output_file = 'log_mel_visualization.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    
    print(f"\n{'─'*60}")
    print(f"✓ Visualization saved to: {output_file}")
    print(f"{'─'*60}")
    
    # Show plot
    plt.show()
    
    print("\n" + "="*60)
    print("VISUALIZATION COMPLETE!")
    print("="*60)
    
    return log_mel, input_pytorch, input_tensorflow


def example_cnn_usage():
    """Demonstrate how to use the data in CNN"""
    
    print("\n" + "="*60)
    print("EXAMPLE: Using Log-Mel Data in CNN")
    print("="*60)
    
    example_code = """
# ============================================
# PyTorch Example
# ============================================
import torch
import torch.nn as nn
import numpy as np

# Load data
data = np.load('processed-p1/timit/train/DR1_FCJF0_SA1.npz')
log_mel = data['log_mel']  # Shape: (80, 293), already normalized

# Prepare for CNN (add channel dimension)
input_tensor = torch.FloatTensor(log_mel).unsqueeze(0)  # (1, 80, 293)

# Add batch dimension for model
batch_input = input_tensor.unsqueeze(0)  # (1, 1, 80, 293)
# Shape: (batch_size=1, channels=1, height=80, width=293)

# Simple CNN forward pass
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
    def forward(self, x):
        x = torch.relu(self.conv1(x))  # (1, 32, 80, 293)
        x = self.pool(x)                # (1, 32, 40, 146)
        return x

model = SimpleCNN()
output = model(batch_input)
print(f"Output shape: {output.shape}")

# ============================================
# TensorFlow/Keras Example
# ============================================
import tensorflow as tf
from tensorflow import keras

# Load data
log_mel = np.load('file.npz')['log_mel']  # (80, 293)

# Prepare for CNN (add channel dimension)
input_tensor = log_mel[:, :, np.newaxis]  # (80, 293, 1)

# Add batch dimension
batch_input = input_tensor[np.newaxis, :]  # (1, 80, 293, 1)

# Simple CNN model
model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', 
                        padding='same', input_shape=(80, 293, 1)),
    keras.layers.MaxPooling2D((2, 2))
])

output = model(batch_input)
print(f"Output shape: {output.shape}")
    """
    
    print(example_code)
    print("="*60)


if __name__ == "__main__":
    # Main visualization
    npz_path = 'processed-p1/timit/train/DR1_FCJF0_SA1.npz'
    
    log_mel, pytorch_input, tf_input = visualize_log_mel(npz_path)
    
    if log_mel is not None:
        # Show usage examples
        example_cnn_usage()
        
        print("\n✓ All done! Check 'log_mel_visualization.png' for results.")