"""Stable prediction interface for PhishGuard.

This module decouples the Streamlit UI and SQLite database from the underlying
model implementation.

Currently:
    - `USE_REAL_MODEL = False` routes `predict_email(email_text)` to the
      temporary demo module (`utils/demo_predictor.py`).

Future LSTM Integration (for Mohamed Shaker):
    1. Place the trained `.keras` model file and saved tokenizer file inside
       the `model/` directory.
    2. Implement `_load_real_model_assets()` and `_predict_with_lstm_model()`
       below using the EXACT preprocessing, tokenizer format, sequence length,
       and output label mapping from the training notebook/script.
    3. Set `USE_REAL_MODEL = True`.

No changes are required in `pages/1_Email_Analyzer.py`, `pages/2_Statistics.py`,
`utils/database.py`, or `utils/statistics.py`.
"""

from __future__ import annotations

from pathlib import Path

from utils.demo_predictor import predict_email as _demo_predict_email

# Flip this flag to True once the real LSTM model and tokenizer are integrated.
USE_REAL_MODEL: bool = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "model"

# Update these filenames when Mohamed Shaker provides the trained model artifacts.
KERAS_MODEL_PATH = MODEL_DIR / "phishguard_lstm.keras"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.pkl"  # Exact format (e.g., .pkl or .json) to be confirmed.


class PredictionError(Exception):
    """Raised when email prediction fails."""


class ModelFilesNotFoundError(PredictionError):
    """Raised when real model integration is enabled but model files are missing."""


def get_model_status() -> dict:
    """Return metadata describing which prediction engine is currently active."""
    if USE_REAL_MODEL:
        return {
            "is_demo": False,
            "mode_code": "LSTM",
            "label": "LSTM Deep Learning Model",
        }
    return {
        "is_demo": True,
        "mode_code": "DEMO",
        "label": "DEMO MODE – NOT THE FINAL AI MODEL",
    }


def _check_real_model_files() -> None:
    """Verify that the required real model artifacts exist on disk."""
    missing: list[str] = []
    if not KERAS_MODEL_PATH.exists():
        missing.append(KERAS_MODEL_PATH.name)
    if not TOKENIZER_PATH.exists():
        missing.append(TOKENIZER_PATH.name)

    if missing:
        raise ModelFilesNotFoundError(
            "Real LSTM model mode is enabled, but required model files are missing in "
            f"'{MODEL_DIR}': {', '.join(missing)}. "
            "Please add the trained model artifacts or set USE_REAL_MODEL = False."
        )


def _predict_with_lstm_model(email_text: str) -> dict:
    """Placeholder pipeline for Mohamed Shaker's trained LSTM model.

    Integration Checklist (confirm exact settings from training code — do NOT guess):
        1. Load trained `.keras` model:
           - e.g., `tensorflow.keras.models.load_model(KERAS_MODEL_PATH)` (cached once).
        2. Load saved tokenizer file:
           - Confirm whether the tokenizer was saved as Pickle (`.pkl`), JSON (`.json`),
             or Keras TextVectorization layer inside the `.keras` model.
        3. Text preprocessing:
           - Apply the exact same cleaning steps used during training (lowercasing,
             URL/HTML stripping, punctuation handling, etc.).
        4. Tokenization:
           - Convert the preprocessed text into integer token sequences using the
             saved tokenizer (`tokenizer.texts_to_sequences([cleaned_text])`).
        5. Padding:
           - Pad/truncate sequences using the exact `maxlen`, `padding`, and
             `truncating` values used during model training (`pad_sequences(...)`).
        6. Model prediction:
           - Run `raw_output = model.predict(padded_sequence, verbose=0)`.
        7. Convert model output into `Phishing` or `Legitimate`:
           - Confirm whether output is a single sigmoid probability or 2-class softmax,
             and confirm which class index corresponds to `Phishing` vs `Legitimate`.
           - Return:
             {
                 "prediction": "Phishing" or "Legitimate",
                 "confidence": float_percentage_0_to_100,
                 "explanation": "Short summary from the LSTM model output.",
                 "is_demo": False,
             }
    """
    _check_real_model_files()
    raise PredictionError(
        "Model files were found, but `_predict_with_lstm_model()` in `utils/prediction.py` "
        "still needs the exact preprocessing, padding length, and label mapping from training."
    )


def predict_email(email_text: str) -> dict:
    """Analyze email text and return a standardized prediction dictionary.

    Args:
        email_text: Raw email body/content pasted by the user.

    Returns:
        dict with keys:
            - prediction (str): "Phishing" or "Legitimate"
            - confidence (float): Confidence percentage (0.0 to 100.0)
            - explanation (str): Human-readable explanation of the result
            - is_demo (bool): True when using the temporary demo module
    """
    if not isinstance(email_text, str) or not email_text.strip():
        raise ValueError("Please provide non-empty email text for analysis.")

    if not USE_REAL_MODEL:
        try:
            result = _demo_predict_email(email_text)
        except ValueError:
            raise
        except Exception as exc:
            raise PredictionError(f"Demo predictor failed: {exc}") from exc
        result.setdefault("is_demo", True)
        return result

    return _predict_with_lstm_model(email_text)
