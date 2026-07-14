import sys

from sentiment_lib import build_word_index, load_model, predict_scores


def main():
    model = load_model()
    word_index = build_word_index()

    sentences = sys.argv[1:]
    if not sentences:
        sentences = [
            "This movie was absolutely fantastic, I loved every minute of it.",
            "Waste of time. Terrible acting and a boring plot.",
            "It was okay, not great but not bad either.",
        ]

    scores = predict_scores(model, word_index, sentences)
    for sentence, score in zip(sentences, scores):
        label = "positive" if score >= 0.5 else "negative"
        print(f"[{label} {score:.3f}] {sentence}")


if __name__ == "__main__":
    main()
