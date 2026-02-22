import numpy as np
import matplotlib.pyplot as plt
import librosa.display

data    = np.load("processed-p1/timit/test/DR1_FAKS0_SA1.npz", allow_pickle=True)
log_mel = data["log_mel"]

plt.figure(figsize=(10, 4))
librosa.display.specshow(log_mel, x_axis="time", y_axis="mel")
plt.colorbar()
plt.savefig("DR1_FAKS0_SA1.png", dpi=150)
plt.close()