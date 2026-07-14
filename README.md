# tensorflow-starter

Minimal Python project with [TensorFlow](https://github.com/tensorflow/tensorflow) as a dependency.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Sentiment analysis

`sentiment.py` trains a text classification model (IMDB movie review sentiment) using `tf.keras`:

```bash
python sentiment.py
```

Trains a Bidirectional LSTM with dropout regularization, using early stopping on validation loss (up to 20 epochs). Reports test accuracy (~87%) and saves the trained model to `sentiment_model.keras`.

## Predict on your own text

`predict.py` loads the trained model and scores custom sentences:

```bash
python predict.py "This movie was great" "I hated every second of it"
```

Run with no arguments to see it score a few built-in example sentences. Note: this small model struggles with negation (e.g. "did not enjoy") — it's a known limitation of a lightweight LSTM trained on a small dataset, not a bug.
