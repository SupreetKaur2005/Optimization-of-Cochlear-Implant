# data/npz_loader.py
import glob
import numpy as np
import tensorflow as tf
import re

def list_npz_files(npz_dir: str):
    """Return sorted list of .npz file paths."""
    return sorted(glob.glob(npz_dir.rstrip("/") + "/*.npz"))


def extract_sentence(transcript: str) -> str:
    """
    
    Rule:
      - Remove the first two fields if they are integers (start, end)
      - Keep everything after that as the sentence
    """
    s = transcript.strip()

    # Match: optional spaces + int + spaces + int + spaces + (sentence)
    m = re.match(r"^\s*\d+\s+\d+\s+(.*)$", s)
    if m:
        return m.group(1).strip()

    # Fallback: if format is different, return the string as-is
    return s

def load_one_npz(path: str):
    """
    Loads a single utterance.
    Returns:
      mel_TF: (T, F=80) float32
      sentence: python str
      T: int
    """
    d = np.load(path, allow_pickle=False)

    # log_mel stored as (80, T)
    mel = d["log_mel"].astype(np.float32)
    if mel.ndim != 2 or mel.shape[0] != 80:
        raise ValueError(f"Expected log_mel shape (80, T). Got {mel.shape} in {path}")

    # transcript stored as scalar string
    transcript = str(d["transcript"])
    sentence = extract_sentence(transcript)

    # Convert to time-major (T, 80)
    mel_TF = mel.T
    T = mel_TF.shape[0]
    return mel_TF, sentence, np.int32(T)

def make_tf_dataset(npz_paths):
    """
    tf.data dataset that yields:
      mel:  (T, 80) float32  (variable T)
      text: () tf.string
      mel_len: () int32
    """
    def gen():
        for p in npz_paths:
            mel, sentence, T = load_one_npz(p)
            yield mel, sentence, T

    return tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(None, 80), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.string),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        )
    )