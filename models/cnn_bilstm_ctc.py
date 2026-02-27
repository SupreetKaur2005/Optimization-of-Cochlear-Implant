# models/cnn_bilstm_ctc.py
import tensorflow as tf
from tensorflow.keras import layers, Model

def build_asr_model(
    n_mels=80,
    vocab_size=29,          # len("abcdefghijklmnopqrstuvwxyz' .") = 29
    cnn_channels=(32, 64, 128),
    lstm_hidden=256,
    lstm_layers=2,
    dropout=0.2
):
    """
    ASR model for log-mel input and sentence output using CTC.

    Input:
      mel: (B, T, 80)

    Output:
      logits: (B, T, vocab_size + 1)
      where last class is CTC blank.
    """
    mel_in = layers.Input(shape=(None, n_mels), name="mel")  # (B, T, 80)

    # Add a channel dim for Conv2D: (B, T, 80, 1)
    x = layers.Lambda(lambda z: tf.expand_dims(z, axis=-1), name="add_channel")(mel_in)

    # CNN feature extractor (learn local TF patterns)
    for i, ch in enumerate(cnn_channels, start=1):
        x = layers.Conv2D(ch, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.Dropout(dropout, name=f"drop{i}")(x)

        # Pool only in frequency to reduce F, keep time T
        x = layers.MaxPool2D(pool_size=(1, 2), name=f"pool{i}")(x)

    # Now x is (B, T, F', C). Flatten per timestep -> (B, T, F'*C)
    x = layers.TimeDistributed(layers.Flatten(), name="flatten_per_timestep")(x)

    # BiLSTM stack (learn temporal dependencies)
    for j in range(lstm_layers):
        x = layers.Bidirectional(
            layers.LSTM(lstm_hidden, return_sequences=True, dropout=dropout, name=f"lstm{j+1}"),
            name=f"bilstm{j+1}"
        )(x)

    # Per-time-step character logits (+1 blank for CTC)
    logits = layers.Dense(vocab_size + 1, name="char_logits")(x)

    return Model(inputs=mel_in, outputs=logits, name="CNN_BiLSTM_CTC_ASR")