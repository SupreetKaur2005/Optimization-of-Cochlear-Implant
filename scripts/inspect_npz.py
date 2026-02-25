import numpy as np

path = "PATH/TO/ONE_FILE.npz"
d = np.load(path)
print("Keys:", d.files)
print("log_mel shape:", d["log_mel"].shape, d["log_mel"].dtype)
print("transcript:", d["transcript"])