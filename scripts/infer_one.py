# scripts/infer_one.py
import numpy as np
import tensorflow as tf

from data.npz_loader import load_one_npz
from data.text import char_vocab, ids_to_text, normalize_text

def greedy_decode(logits, blank_id):
    """
    logits: (T, V+1)
    returns: list of token ids after collapsing repeats and removing blanks
    """
    pred = tf.argmax(logits, axis=-1).numpy().tolist()
    out = []
    prev = None
    for p in pred:
        if p != prev and p != blank_id:
            out.append(p)
        prev = p
    return out

def main():
    model = tf.keras.models.load_model("checkpoints/asr_ctc.keras", compile=False)

    # Load one file
    path = "PATH/TO/ONE_FILE.npz"
    mel, sentence, T = load_one_npz(path)  # mel: (T, 80)

    # Run model
    logits = model(mel[None, :, :], training=False)[0]  # (T, V+1)

    chars = char_vocab()
    blank_id = len(chars)  # last index
    pred_ids = greedy_decode(logits, blank_id=blank_id)
    pred_text = ids_to_text(pred_ids, chars)

    print("Ground truth:", sentence)
    print("Predicted  :", pred_text)

if __name__ == "__main__":
    main()