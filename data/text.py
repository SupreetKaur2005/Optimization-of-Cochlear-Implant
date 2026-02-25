# data/text.py
import tensorflow as tf

def char_vocab():
    """
    Character set for sentence transcription.
    Keep it small and stable.
    """
    chars = list("abcdefghijklmnopqrstuvwxyz' .")
    return chars

def make_char_table(chars):
    """
    Creates a lookup table mapping char -> id.
    Unknown chars map to space.
    """
    keys = tf.constant(chars, dtype=tf.string)
    vals = tf.range(tf.size(keys), dtype=tf.int32)

    table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(keys, vals),
        default_value=tf.constant(chars.index(" "), tf.int32)  # unknown -> space
    )
    return table

def normalize_text(s: tf.Tensor) -> tf.Tensor:
    """
    Normalize transcript:
      - lowercase
      - remove unsupported characters -> space
      - collapse multiple spaces
    """
    s = tf.strings.lower(s)
    s = tf.strings.regex_replace(s, r"[^a-z' .]", " ")
    s = tf.strings.regex_replace(s, r"\s+", " ")
    return tf.strings.strip(s)

def text_to_ids(text: tf.Tensor, table: tf.lookup.StaticHashTable):
    """
    Convert string -> vector of char ids (1D int32).
    """
    text = normalize_text(text)
    chars = tf.strings.unicode_split(text, "UTF-8")
    ids = table.lookup(chars)
    return ids

def ids_to_text(ids, chars):
    """
    Convert list of ids back to string (python-side).
    """
    return "".join(chars[i] for i in ids)