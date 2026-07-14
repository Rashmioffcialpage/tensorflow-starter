import re
import sys

import tensorflow as tf

MAX_LEN = 200
MODEL_PATH = "sentiment_model.keras"

PAD, START, UNK, UNUSED = 0, 1, 2, 3


def build_word_index():
    raw_index = tf.keras.datasets.imdb.get_word_index()
    word_index = {word: idx + 3 for word, idx in raw_index.items()}
    return word_index


def encode(text, word_index):
    tokens = re.findall(r"[a-z']+", text.lower())
    ids = [START] + [word_index.get(token, UNK) for token in tokens]
    return ids


def predict(model, word_index, sentences):
    sequences = [encode(sentence, word_index) for sentence in sentences]
    padded = tf.keras.preprocessing.sequence.pad_sequences(sequences, maxlen=MAX_LEN)
    scores = model.predict(padded, verbose=0).flatten()
    for sentence, score in zip(sentences, scores):
        label = "positive" if score >= 0.5 else "negative"
        print(f"[{label} {score:.3f}] {sentence}")


def main():
    model = tf.keras.models.load_model(MODEL_PATH)
    word_index = build_word_index()

    sentences = sys.argv[1:]
    if not sentences:
        sentences = [
            "This movie was absolutely fantastic, I loved every minute of it.",
            "Waste of time. Terrible acting and a boring plot.",
            "It was okay, not great but not bad either.",
        ]

    predict(model, word_index, sentences)


if __name__ == "__main__":
    main()
