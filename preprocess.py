"""PhishGuard preprocessing: raw email -> model input.
Keep this file next to clean_text.py, tokenizer.json and config.json."""
import inspect
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import clean_text as _ct

CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
WORD_INDEX = json.loads((HERE / "tokenizer.json").read_text(encoding="utf-8"))["word_index"]
INDEX_WORD = {i: w for w, i in WORD_INDEX.items()}

MAX_LEN = CONFIG["max_len"]
VOCAB_SIZE = CONFIG["vocab_size"]
PADDING = CONFIG["padding"]
TRUNCATING = CONFIG["truncating"]
PAD_ID = CONFIG["pad_id"]
OOV_ID = CONFIG["oov_id"]
LABELS = {int(k): v for k, v in CONFIG["label_mapping"].items()}
CLASS_WEIGHTS = {int(k): v for k, v in CONFIG["class_weights"].items()}


def clean_text(raw_email):
    fn = _ct.clean_text
    if "dataset_source" in inspect.signature(fn).parameters:
        return fn(raw_email, dataset_source=None)
    return fn(raw_email)


def encode_clean_text(text):
    ids = [WORD_INDEX.get(w, OOV_ID) for w in text.split()]
    ids = ids[:MAX_LEN] if TRUNCATING == "post" else ids[-MAX_LEN:]
    pad = [PAD_ID] * (MAX_LEN - len(ids))
    return ids + pad if PADDING == "post" else pad + ids


def text_to_model_input(raw_email):
    """raw email string -> int32 array, shape (1, MAX_LEN)"""
    return np.array([encode_clean_text(clean_text(raw_email))], dtype=np.int32)


def sequence_to_text(seq):
    return " ".join(INDEX_WORD.get(int(i), "<OOV>") for i in seq if int(i) != PAD_ID)


def load_splits(folder=HERE):
    """-> X_train, y_train, X_val, y_val, X_test, y_test"""
    names = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]
    return tuple(np.load(Path(folder) / f"{n}.npy") for n in names)


def predict_email(model, raw_email):
    """Keras model + raw email -> (label name, {label: probability})"""
    probs = model.predict(text_to_model_input(raw_email), verbose=0)[0]
    best = int(np.argmax(probs))
    return LABELS[best], {LABELS[i]: float(p) for i, p in enumerate(probs)}
