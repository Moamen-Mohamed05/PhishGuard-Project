"""Unified dual-model (LSTM + BiLSTM) inference and comparison module for PhishGuard."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

USE_REAL_MODEL = True

SECURITY_FIRST = True

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

try:
    from model.clean_text import clean_text
except ImportError:
    try:
        from clean_text import clean_text  # type: ignore
    except ImportError:
        def clean_text(text: str) -> str:
            text = str(text).lower().strip()
            return re.sub(r"\s+", " ", text)


class ModelFilesNotFoundError(FileNotFoundError):
    """Raised when required model weights, config, or tokenizer files are missing."""


class PredictionError(RuntimeError):
    """Raised when model inference fails during execution."""


def get_model_status() -> dict[str, Any]:
    """Returns current model mode metadata for UI banners and SQLite logging."""
    if not USE_REAL_MODEL:
        return {
            "is_demo": True,
            "mode_code": "DEMO",
            "mode_label": "DEMO MODE – NOT THE FINAL AI MODEL",
        }

    bilstm_ready = (MODEL_DIR / "bilstm_predict.py").exists() and (
        MODEL_DIR / "best_bilstm_model.pth"
    ).exists()
    label = (
        "LSTM + BiLSTM Deep Learning Models"
        if bilstm_ready
        else "LSTM Deep Learning Model"
    )
    return {
        "is_demo": False,
        "mode_code": "LSTM",  
        "mode_label": label,
    }



class PhishGuardLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout1d(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lengths = torch.clamp((x != 0).sum(dim=1), min=1)
        emb = self.embedding(x)
        emb = self.embed_dropout(emb.permute(0, 2, 1)).permute(0, 2, 1)

        packed = pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, _) = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=x.size(1)
        )

        last_hidden = h_n[-1]
        mask = (x != 0).unsqueeze(-1).float()
        mean_pool = (lstm_out * mask).sum(dim=1) / lengths.unsqueeze(-1).float()
        return self.classifier(torch.cat([last_hidden, mean_pool], dim=1))


_CACHED_ARTIFACTS = None


def _safe_torch_load(filepath: Path, device: torch.device) -> Any:
    """Loads PyTorch checkpoints safely across PyTorch 2.x versions."""
    try:
        return torch.load(filepath, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(filepath, map_location=device)


def _load_all_models():
    global _CACHED_ARTIFACTS
    if _CACHED_ARTIFACTS is not None:
        return _CACHED_ARTIFACTS

    required_files = ["lstm_best.pt", "config.json", "tokenizer.json"]
    missing = [name for name in required_files if not (MODEL_DIR / name).exists()]
    if missing:
        raise ModelFilesNotFoundError(
            f"Missing required files inside 'model/' directory: {', '.join(missing)}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(MODEL_DIR / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(MODEL_DIR / "tokenizer.json", "r", encoding="utf-8") as f:
        tok_data = json.load(f)

    vocab_size = int(cfg["vocab_size"])
    max_len = int(cfg["max_len"])
    word_index = tok_data.get("word_index", tok_data)

    lstm_model = PhishGuardLSTM(vocab_size=vocab_size, num_classes=3).to(device)
    lstm_ckpt = _safe_torch_load(MODEL_DIR / "lstm_best.pt", device)
    state_dict = (
        lstm_ckpt["model_state_dict"]
        if isinstance(lstm_ckpt, dict) and "model_state_dict" in lstm_ckpt
        else lstm_ckpt
    )
    lstm_model.load_state_dict(state_dict)
    lstm_model.eval()

    bilstm_fn = None
    bilstm_error = None
    if (MODEL_DIR / "bilstm_predict.py").exists() and (
        MODEL_DIR / "best_bilstm_model.pth"
    ).exists():
        prev_cwd = os.getcwd()
        try:
            os.chdir(MODEL_DIR)
            from model import bilstm_predict

            bilstm_fn = bilstm_predict.predict_email
        except Exception as exc:
            bilstm_error = str(exc)
        finally:
            os.chdir(prev_cwd)

    _CACHED_ARTIFACTS = (
        lstm_model,
        bilstm_fn,
        bilstm_error,
        word_index,
        vocab_size,
        max_len,
        device,
    )
    return _CACHED_ARTIFACTS


def _format_three_class_output(model_name: str, probs_dict: dict[str, float]) -> dict[str, Any]:
    """إرجاع الفئة الأعلى احتمالاً مباشرة من بين (Legitimate, Spam, Phishing)."""
    legit_p = float(probs_dict.get("Legitimate", 0.0))
    spam_p = float(probs_dict.get("Spam", 0.0))
    phish_p = float(probs_dict.get("Phishing", 0.0))

    predicted_class, top_prob = max(
        [("Legitimate", legit_p), ("Spam", spam_p), ("Phishing", phish_p)],
        key=lambda item: item[1],
    )

    return {
        "model_name": model_name,
        "prediction": predicted_class,
        "raw_class": predicted_class,
        "confidence": round(top_prob, 2),
        "probabilities": {
            "Legitimate": round(legit_p, 2),
            "Spam": round(spam_p, 2),
            "Phishing": round(phish_p, 2),
        },
    }

def _predict_lstm(
    email_text: str,
    lstm_model: nn.Module,
    word_index: dict[str, int],
    vocab_size: int,
    max_len: int,
    device: torch.device,
) -> dict[str, Any]:
    cleaned = clean_text(email_text)
    tokens = cleaned.split()[:max_len]
    ids = [word_index.get(w, 1) for w in tokens]
    ids = [i if i < vocab_size else 1 for i in ids]
    padded = ids + [0] * (max_len - len(ids))

    x_tensor = torch.tensor([padded], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = lstm_model(x_tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    probs_dict = {
        "Legitimate": float(probs[0]) * 100.0,
        "Spam": float(probs[1]) * 100.0,
        "Phishing": float(probs[2]) * 100.0,
    }
    return _format_three_class_output("LSTM", probs_dict)


def _predict_bilstm(email_text: str, bilstm_fn) -> dict[str, Any]:
    prev_cwd = os.getcwd()
    try:
        os.chdir(MODEL_DIR)
        _, raw_probs = bilstm_fn(email_text)
    finally:
        os.chdir(prev_cwd)

    if isinstance(raw_probs, torch.Tensor):
        raw_probs = raw_probs.detach().cpu().numpy()

    class_names = ["Legitimate", "Spam", "Phishing"]
    if isinstance(raw_probs, dict):
        probs_dict = {}
        for idx, name in enumerate(class_names):
            val = raw_probs.get(
                name,
                raw_probs.get(name.lower(), raw_probs.get(idx, raw_probs.get(str(idx), 0.0))),
            )
            probs_dict[name] = float(val)
    else:
        arr = np.asarray(raw_probs, dtype=float).flatten()
        probs_dict = {class_names[i]: float(arr[i]) for i in range(min(3, len(arr)))}

    if probs_dict and max(probs_dict.values()) <= 1.0:
        probs_dict = {k: v * 100.0 for k, v in probs_dict.items()}

    return _format_three_class_output("BiLSTM", probs_dict)


def _predict_with_both_models(email_text: str) -> dict[str, Any]:
    if not email_text or not email_text.strip():
        raise ValueError("Email text cannot be empty.")

    try:
        (
            lstm_model,
            bilstm_fn,
            bilstm_error,
            word_index,
            vocab_size,
            max_len,
            device,
        ) = _load_all_models()

        lstm_res = _predict_lstm(
            email_text, lstm_model, word_index, vocab_size, max_len, device
        )

        if bilstm_fn is None:
            note = (
                f"BiLSTM load note: {bilstm_error}"
                if bilstm_error
                else "BiLSTM files not placed in model/ yet."
            )
            explanation = (
                f"LSTM Result: {lstm_res['prediction']} ({lstm_res['confidence']}%) | "
                f"[Phishing: {lstm_res['probabilities']['Phishing']}%, "
                f"Spam: {lstm_res['probabilities']['Spam']}%, "
                f"Legitimate: {lstm_res['probabilities']['Legitimate']}%] ({note})"
            )
            return {
                "prediction": lstm_res["prediction"],
                "confidence": lstm_res["confidence"],
                "explanation": explanation,
                "is_demo": False,
                "lstm_result": lstm_res,
                "bilstm_result": None,
                "winner_model": "LSTM",
                "agreement": True,
            }

        bilstm_res = _predict_bilstm(email_text, bilstm_fn)
        agreement = lstm_res["prediction"] == bilstm_res["prediction"]

        if agreement:
            winner = (
                bilstm_res
                if bilstm_res["confidence"] >= lstm_res["confidence"]
                else lstm_res
            )
            reason = (
                f"Both models agreed on {winner['prediction']}; "
                f"{winner['model_name']} achieved higher confidence."
            )
        else:
            if SECURITY_FIRST and (
                (lstm_res["prediction"] == "Phishing" and lstm_res["confidence"] >= 60.0)
                or (
                    bilstm_res["prediction"] == "Phishing"
                    and bilstm_res["confidence"] >= 60.0
                )
            ):
                winner = (
                    lstm_res if lstm_res["prediction"] == "Phishing" else bilstm_res
                )
                reason = (
                    f"Models disagreed; prioritized {winner['model_name']} "
                    f"phishing alert for user safety."
                )
            else:
                winner = (
                    bilstm_res
                    if bilstm_res["confidence"] >= lstm_res["confidence"]
                    else lstm_res
                )
                reason = (
                    f"Models disagreed; selected {winner['model_name']} "
                    f"due to higher confidence."
                )

        explanation = (
            f"Best Model: {winner['model_name']} ({winner['confidence']}%) — {reason} || "
            f"LSTM: {lstm_res['prediction']} ({lstm_res['confidence']}% | "
            f"Phishing: {lstm_res['probabilities']['Phishing']}%) vs "
            f"BiLSTM: {bilstm_res['prediction']} ({bilstm_res['confidence']}% | "
            f"Phishing: {bilstm_res['probabilities']['Phishing']}%)."
        )

        return {
            "prediction": winner["prediction"],
            "confidence": winner["confidence"],
            "explanation": explanation,
            "is_demo": False,
            "lstm_result": lstm_res,
            "bilstm_result": bilstm_res,
            "winner_model": winner["model_name"],
            "agreement": agreement,
        }

    except ModelFilesNotFoundError:
        raise
    except Exception as exc:
        raise PredictionError(f"Failed to run LSTM/BiLSTM inference: {exc}") from exc


def predict_email(email_text: str) -> dict[str, Any]:
    if not USE_REAL_MODEL:
        from utils.demo_predictor import predict_email as demo_predict

        return demo_predict(email_text)
    return _predict_with_both_models(email_text)