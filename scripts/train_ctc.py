# scripts/train_ctc.py
import os
import tensorflow as tf

from data.npz_loader import list_npz_files, make_tf_dataset
from data.text import char_vocab, make_char_table
from data.batching import prepare_ctc_batches
from models.cnn_bilstm_ctc import build_asr_model

class CTCTrainer(tf.keras.Model):
    """
    Custom trainer because CTC loss needs:
      - label sequences + label lengths
      - logit lengths
    """
    def __init__(self, base_model):
        super().__init__()
        self.base = base_model

    def train_step(self, batch):
        mel, y, mel_len, y_len = batch

        with tf.GradientTape() as tape:
            logits = self.base(mel, training=True)  # (B, T, V+1)

            # Logit lengths = time steps after CNN (we preserved time, so it's logits.shape[1])
            logit_len = tf.fill([tf.shape(mel)[0]], tf.shape(logits)[1])

            loss = tf.nn.ctc_loss(
                labels=y,
                logits=logits,
                label_length=y_len,
                logit_length=logit_len,
                logits_time_major=False,
                blank_index=-1
            )
            loss = tf.reduce_mean(loss)

        grads = tape.gradient(loss, self.base.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.base.trainable_variables))
        return {"loss": loss}

def main():
    # ✅ Put all your NPZ files in one folder and set this path
    npz_dir = "PATH/TO/YOUR/NPZ_FOLDER"

    paths = list_npz_files(npz_dir)
    if len(paths) == 0:
        raise RuntimeError("No NPZ files found. Check npz_dir path.")

    # Basic split (80/20)
    split = int(0.8 * len(paths))
    train_paths = paths[:split]
    val_paths = paths[split:]

    # Build vocab + lookup table
    chars = char_vocab()
    table = make_char_table(chars)

    # Build datasets
    ds_train_raw = make_tf_dataset(train_paths)
    ds_val_raw   = make_tf_dataset(val_paths)

    ds_train = prepare_ctc_batches(ds_train_raw, table, batch_size=8, shuffle=True)
    ds_val   = prepare_ctc_batches(ds_val_raw, table, batch_size=8, shuffle=False)

    # Build model
    model = build_asr_model(n_mels=80, vocab_size=len(chars))

    # Wrap with trainer
    trainer = CTCTrainer(model)
    trainer.compile(optimizer=tf.keras.optimizers.Adam(1e-3))

    # Train
    trainer.fit(ds_train, epochs=10)

    # Save base model (for inference)
    os.makedirs("checkpoints", exist_ok=True)
    model.save("checkpoints/asr_ctc.keras")
    print("Saved model to checkpoints/asr_ctc.keras")

if __name__ == "__main__":
    main()