import re

import tensorflow as tf

MAX_LEN = 200
MODEL_PATH = "sentiment_model.keras"

PAD, START, UNK, UNUSED = 0, 1, 2, 3


def build_word_index():
    raw_index = tf.keras.datasets.imdb.get_word_index()
    return {word: idx + 3 for word, idx in raw_index.items()}


def encode(text, word_index):
    tokens = re.findall(r"[a-z']+", text.lower())
    return [START] + [word_index.get(token, UNK) for token in tokens]


def load_model(model_path=MODEL_PATH):
    return tf.keras.models.load_model(model_path)


def predict_scores(model, word_index, texts):
    sequences = [encode(text, word_index) for text in texts]
    padded = tf.keras.preprocessing.sequence.pad_sequences(sequences, maxlen=MAX_LEN)
    return model.predict(padded, verbose=0).flatten().tolist()
