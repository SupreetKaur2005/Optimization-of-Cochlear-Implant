import numpy as np

data = np.load("checkpoints/weights_for_analysis.npz", allow_pickle=True)

print("=== CNN FILTER STATS ===")
for key in ['cnn.0.weight', 'cnn.1.weight', 'cnn.5.weight', 'cnn.6.weight', 'cnn.10.weight', 'cnn.11.weight']:
    w = data[key]
    print(f"{key}: shape={w.shape}, mean={w.mean():.4f}, std={w.std():.4f}, "
          f"min={w.min():.4f}, max={w.max():.4f}, "
          f"dead_filters={int((w.reshape(w.shape[0],-1).std(axis=1) < 0.01).sum())}/{w.shape[0]}")

print("\n=== FC WEIGHT STATS (per output character) ===")
fc_w = data['fc.weight']  # shape (30, 768)
fc_b = data['fc.bias']
chars = list("abcdefghijklmnopqrstuvwxyz '") + ['<blank>']
print(f"fc.weight shape: {fc_w.shape}")
for i, c in enumerate(chars):
    row = fc_w[i]
    print(f"  [{i:2d}] '{c}': norm={np.linalg.norm(row):.4f}, mean={row.mean():.4f}, "
          f"std={row.std():.4f}, bias={fc_b[i]:.4f}, "
          f"top3_units={np.argsort(np.abs(row))[-3:][::-1].tolist()}")

print("\n=== LSTM WEIGHT NORMS ===")
lstm_keys = [k for k in data.files if 'lstm' in k and k.endswith('_norm')]
for k in sorted(lstm_keys):
    print(f"  {k}: {float(data[k]):.4f}")

print("\n=== LSTM ROW NORM STATS (gate activity) ===")
row_norm_keys = [k for k in data.files if k.endswith('_row_norms') and 'lstm' in k]
for k in sorted(row_norm_keys):
    rn = data[k]
    shape_key = k.replace('_row_norms', '_shape')
    shape = data[shape_key].tolist()
    gate_size = shape[0] // 4
    gates = {'i': rn[:gate_size], 'f': rn[gate_size:2*gate_size],
             'g': rn[2*gate_size:3*gate_size], 'o': rn[3*gate_size:]}
    print(f"  {k.replace('_row_norms','')} | shape={shape}")
    for g, vals in gates.items():
        print(f"    gate={g}: mean={vals.mean():.4f}, std={vals.std():.4f}, "
              f"max={vals.max():.4f}, min={vals.min():.4f}")

print("\n=== LAYERNORM SCALE WEIGHTS ===")
ln_w = data['lstm_norm.weight']
print(f"  shape={ln_w.shape}, mean={ln_w.mean():.4f}, std={ln_w.std():.4f}")
print(f"  top10 most active dims: {np.argsort(np.abs(ln_w))[-10:][::-1].tolist()}")
print(f"  bottom10 least active: {np.argsort(np.abs(ln_w))[:10].tolist()}")
print(f"  dims near-zero (|w|<0.1): {int((np.abs(ln_w) < 0.1).sum())}")

print("\n=== CNN FILTER FREQUENCY TUNING ===")
for key in ['cnn.0.weight', 'cnn.5.weight', 'cnn.10.weight']:
    w = data[key]  # (out_ch, in_ch, kH, kW)
    filter_energy = w.reshape(w.shape[0], -1)
    freq_response = np.abs(w).mean(axis=(0, 1, 2))  # mean over filters and height
    print(f"\n{key} — freq axis energy (80 bins compressed to {len(freq_response)}):")
    print("  " + " ".join(f"{v:.3f}" for v in freq_response))