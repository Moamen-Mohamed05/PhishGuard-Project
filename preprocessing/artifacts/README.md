# PhishGuard preprocessing artifacts

Task: classify an email as 0 = Legitimate, 1 = Spam, 2 = Phishing (3 classes).

## Files
| File | What it is |
|---|---|
| X_train / X_val / X_test .npy | int32 sequences, shape (N, max_len) |
| y_train / y_val / y_test .npy | int64 labels 0/1/2 (sparse, not one-hot) |
| splits/train.csv, val.csv, test.csv | cleaned text + label for each split |
| tokenizer.json | word_index (0 = PAD, 1 = OOV), fitted on train only |
| vocab.txt | real words only, one per line, in index order (starts at id 2) |
| config.json | vocab_size, max_len, padding, class_weights, versions |
| clean_text.py, preprocess.py | raw email -> model input (use in the web app) |
| requirements.txt | packages needed to run preprocess.py |

## Rules
- Embedding input_dim = vocab_size, padding is post, so mask_zero=True works.
  (Newer Keras may print a UserWarning about masks with LSTM. It is harmless: we checked that padding is ignored.)
- Loss = sparse_categorical_crossentropy, last layer = Dense(3, softmax).
- The classes are imbalanced: pass class_weight and report macro-F1 + per-class recall.
- Use X_val for tuning. Touch X_test only once, at the end.
- Never change max_len or the vocabulary by hand. Re-run the notebook instead.
- Reading splits/*.csv with pandas? Use `pd.read_csv(path, keep_default_na=False)`, otherwise texts like "null" or "nan" turn into NaN.

## Train (Keras example)
```python
import json
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

cfg = json.load(open("config.json"))
X_train, y_train = np.load("X_train.npy"), np.load("y_train.npy")
X_val, y_val = np.load("X_val.npy"), np.load("y_val.npy")
class_weight = {int(k): v for k, v in cfg["class_weights"].items()}

model = keras.Sequential([
    layers.Input(shape=(cfg["max_len"],)),
    layers.Embedding(cfg["vocab_size"], 128, mask_zero=True),
    layers.Bidirectional(layers.LSTM(64)),
    layers.Dropout(0.4),
    layers.Dense(3, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, validation_data=(X_val, y_val),
          epochs=5, batch_size=64, class_weight=class_weight)
```

## Load everything with the helper
```python
from preprocess import load_splits, CLASS_WEIGHTS, LABELS, VOCAB_SIZE, MAX_LEN
X_train, y_train, X_val, y_val, X_test, y_test = load_splits()
```

## Predict on a new email
```python
from preprocess import predict_email
label, probs = predict_email(model, raw_email_text)
```

## Using Keras TextVectorization instead (optional)
vocab.txt matches our ids, so the vocabulary can be reused as is:
```python
words = [w for w in open("vocab.txt", encoding="utf-8").read().split("\n") if w]
vec = keras.layers.TextVectorization(
    vocabulary=words, standardize=None, split="whitespace",
    output_sequence_length=cfg["max_len"])
```
Only for text that already went through clean_text().

## This build
- vocab_size = 50000, max_len = 560, padding = post, truncating = post
- train / val / test = 64054 / 13460 / 13457
- class weights = {0: 0.6147, 1: 1.0142, 2: 2.5818}
- data fingerprint = 1849ccb090dc5070
