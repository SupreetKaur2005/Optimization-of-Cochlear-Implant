import tensorflow as tf
from models.cnn_bilstm_ctc import build_asr_model
from data.text import char_vocab

def test_forward_pass():
    chars = char_vocab()
    model = build_asr_model(n_mels=80, vocab_size=len(chars))

    x = tf.random.normal([2, 300, 80])  # (B, T, 80)
    y = model(x, training=False)
    assert y.shape[0] == 2
    assert y.shape[-1] == len(chars) + 1