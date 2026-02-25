# data/batching.py
import tensorflow as tf
from .text import text_to_ids

def prepare_ctc_batches(ds, table, batch_size=8, shuffle=True, seed=42):
    """
    Converts dataset (mel, text, mel_len) into:
      mel: (B, Tmax, 80)
      y:   (B, Umax)  int32
      mel_len: (B,)
      y_len:   (B,)
    """
    if shuffle:
        ds = ds.shuffle(2000, seed=seed, reshuffle_each_iteration=True)

    def encode(mel, text, mel_len):
        y = text_to_ids(text, table)           # (U,)
        y_len = tf.shape(y)[0]
        return mel, y, mel_len, y_len

    ds = ds.map(encode, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.padded_batch(
        batch_size,
        padded_shapes=(
            [None, 80],   # mel padded in time
            [None],       # y padded in length
            [],           # mel_len scalar
            []            # y_len scalar
        ),
        padding_values=(
            0.0,
            tf.cast(0, tf.int32),
            tf.cast(0, tf.int32),
            tf.cast(0, tf.int32)
        )
    ).prefetch(tf.data.AUTOTUNE)

    return ds