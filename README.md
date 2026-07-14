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

Trains a small embedding + dense network for 5 epochs and reports test accuracy (~82%).
