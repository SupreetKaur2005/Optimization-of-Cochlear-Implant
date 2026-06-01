#!/usr/bin/env python3
"""
test_img.py
===========
TIMIT Preprocessed Feature Inspector and Visualizer
Visualizes both log-Mel spectrogram and CI electrodogram from the preprocessed .npz files.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")  # Save to file without requiring a display

def visualize_features(npz_path='processed-p1/timit/train/DR1_FCJF0_SA1.npz', output_file='feature_visualization.png'):
    """
    Visualize both log-mel spectrogram and electrodogram from the preprocessed .npz file.
    """
    if not os.path.exists(npz_path):
        print(f"ERROR: File not found: {npz_path}")
        return
    
    print("=" * 60)
    print(" TIMIT PREPROCESSED FEATURE VISUALIZER")
    print("=" * 60)
    print(f"\nLoading: {npz_path}")
    
    try:
        data = np.load(npz_path, allow_pickle=True)
        log_mel = data['log_mel']
        electrodogram = data['electrodogram'] if 'electrodogram' in data else None
        transcript = data['transcript']
    except Exception as e:
        print(f"ERROR loading file: {e}")
        return

    # Print basic info
    print("\n" + "-" * 60)
    print("DATA INFORMATION")
    print("-" * 60)
    print(f"Log-Mel Spectrogram shape : {log_mel.shape}")
    if electrodogram is not None:
        print(f"Electrodogram shape       : {electrodogram.shape}")
    else:
        print("Electrodogram shape       : Not found in this file")
    print(f"Transcript                : {transcript}")

    # Stats
    print("\n" + "-" * 60)
    print("STATISTICS")
    print("-" * 60)
    print(f"Log-Mel Min/Max/Mean/Std  : {log_mel.min():.4f} / {log_mel.max():.4f} / {log_mel.mean():.4f} / {log_mel.std():.4f}")
    if electrodogram is not None:
        print(f"Electrodogram Min/Max/Mean/Std: {electrodogram.min():.4f} / {electrodogram.max():.4f} / {electrodogram.mean():.4f} / {electrodogram.std():.4f}")

    # Visualisation
    fig = plt.figure(figsize=(18, 11))
    
    # Panel 1: Log-Mel Spectrogram
    ax1 = plt.subplot(2, 3, 1)
    im1 = ax1.imshow(log_mel, aspect='auto', origin='lower', cmap='viridis', interpolation='nearest')
    ax1.set_title('Log-Mel Spectrogram\n(Normal Hearing Reference)', fontweight='bold', fontsize=12)
    ax1.set_xlabel('Time Frames', fontsize=10)
    ax1.set_ylabel('Mel Frequency Bins', fontsize=10)
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label('Normalized Value', fontsize=9)
    ax1.grid(False)

    # Panel 2: Electrodogram
    ax2 = plt.subplot(2, 3, 2)
    if electrodogram is not None:
        im2 = ax2.imshow(electrodogram, aspect='auto', origin='lower', cmap='inferno', interpolation='nearest')
        ax2.set_title(f'Electrodogram\n({electrodogram.shape[0]} Channels)', fontweight='bold', fontsize=12)
        ax2.set_xlabel('Time Frames', fontsize=10)
        ax2.set_ylabel('Electrode Channel', fontsize=10)
        cbar2 = plt.colorbar(im2, ax=ax2)
        cbar2.set_label('Compressed Envelope', fontsize=9)
    else:
        ax2.text(0.5, 0.5, "No Electrodogram\nKey Found", ha='center', va='center', fontsize=14, color='red')
        ax2.set_title('Electrodogram', fontweight='bold', fontsize=12)
    ax2.grid(False)

    # Panel 3: Time Evolution Slice (Dual Y-Axis)
    ax3 = plt.subplot(2, 3, 3)
    t = np.arange(log_mel.shape[1])
    ax3.plot(t, log_mel.mean(axis=0), color='#1f77b4', linewidth=1.5, label='Mean Log-Mel')
    ax3.set_xlabel('Time Frames', fontsize=10)
    ax3.set_ylabel('Log-Mel Mean (Normalized)', color='#1f77b4', fontsize=10)
    ax3.tick_params(axis='y', labelcolor='#1f77b4')
    ax3.grid(True, alpha=0.3, linestyle='--')

    if electrodogram is not None:
        ax3_twin = ax3.twinx()
        t_elec = np.arange(electrodogram.shape[1])
        ax3_twin.plot(t_elec, electrodogram.mean(axis=0), color='#d62728', linewidth=1.5, label='Mean Electrodogram')
        ax3_twin.set_ylabel('Electrodogram Mean', color='#d62728', fontsize=10)
        ax3_twin.tick_params(axis='y', labelcolor='#d62728')

    ax3.set_title('Mean Amplitude over Time\n(Temporal Tracking)', fontweight='bold', fontsize=12)

    # Panel 4: Frequency / Electrode Channel Spectrum (Average across time)
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(log_mel.mean(axis=1), color='#1f77b4', linewidth=2, label='Spectrogram')
    ax4.set_xlabel('Frequency Bin / Channel', fontsize=10)
    ax4.set_ylabel('Mean Intensity', color='#1f77b4', fontsize=10)
    ax4.tick_params(axis='y', labelcolor='#1f77b4')
    ax4.grid(True, alpha=0.3, linestyle='--')

    if electrodogram is not None:
        ax4_twin = ax4.twinx()
        ax4_twin.plot(electrodogram.mean(axis=1), color='#d62728', linewidth=2, label='Electrodogram')
        ax4_twin.set_ylabel('Mean Electrode Current', color='#d62728', fontsize=10)
        ax4_twin.tick_params(axis='y', labelcolor='#d62728')
        
    ax4.set_title('Channel-wise Intensity Spectrum\n(Averaged over Time)', fontweight='bold', fontsize=12)

    # Panel 5: Correlation Matrix between Log-Mel and Electrodogram
    ax5 = plt.subplot(2, 3, 5)
    if electrodogram is not None:
        # Compute correlation between rows of spectrogram and electrodogram
        T = min(log_mel.shape[1], electrodogram.shape[1])
        corr_matrix = np.corrcoef(log_mel[:, :T], electrodogram[:, :T])[:log_mel.shape[0], log_mel.shape[0]:]
        im5 = ax5.imshow(corr_matrix, aspect='auto', origin='lower', cmap='coolwarm', vmin=-1.0, vmax=1.0)
        ax5.set_title('Cross-Correlation Matrix\n(Mel Bins vs Electrode Channels)', fontweight='bold', fontsize=12)
        ax5.set_xlabel('Electrode Channel', fontsize=10)
        ax5.set_ylabel('Mel Frequency Bin', fontsize=10)
        cbar5 = plt.colorbar(im5, ax=ax5)
        cbar5.set_label("Pearson's r", fontsize=9)
    else:
        ax5.text(0.5, 0.5, "Correlation requires\nElectrodogram", ha='center', va='center', fontsize=12, color='gray')
        ax5.set_title('Cross-Correlation Matrix', fontweight='bold', fontsize=12)
    ax5.grid(False)

    # Panel 6: Information Panel
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    info = f"""
    SHAPE INFORMATION
    {'='*40}
    Spectrogram Shape : {log_mel.shape}
    Electrodogram Shape: {electrodogram.shape if electrodogram is not None else 'N/A'}
    
    STATISTICS (Spectrogram)
    {'='*40}
    Mean: {log_mel.mean():.4f} (expected ≈ 0)
    Std : {log_mel.std():.4f} (expected ≈ 1)
    Min : {log_mel.min():.4f}
    Max : {log_mel.max():.4f}
    
    STATISTICS (Electrodogram)
    {'='*40}
    Mean: {electrodogram.mean() if electrodogram is not None else 0.0:.4f}
    Std : {electrodogram.std() if electrodogram is not None else 0.0:.4f}
    Min : {electrodogram.min() if electrodogram is not None else 0.0:.4f}
    Max : {electrodogram.max() if electrodogram is not None else 0.0:.4f}
    
    TRANSCRIPT
    {'='*40}
    {transcript}
    """
    
    ax6.text(0.05, 0.95, info, transform=ax6.transAxes,
             fontsize=9, verticalalignment='top', 
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#f8f9fa', alpha=0.9,
                       edgecolor='#ced4da', linewidth=1.5))

    fig.suptitle('Spectrogram & Electrodogram Dual Visualization\n' + 
                 f'File: {os.path.basename(npz_path)}', 
                 fontsize=15, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_file, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print("\n" + "-" * 60)
    print(f"[OK] Visualization saved to: {output_file}")
    print("-" * 60)


if __name__ == "__main__":
    import sys
    npz_path = 'processed-p1/timit/train/DR1_FCJF0_SA1.npz'
    if len(sys.argv) > 1:
        npz_path = sys.argv[1]
    
    visualize_features(npz_path)