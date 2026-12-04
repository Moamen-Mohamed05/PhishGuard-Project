# PhishGuard — Unidirectional LSTM Model (`DL 2`)

This module implements, trains, evaluates, and serves the **Unidirectional Long Short-Term Memory (LSTM)** deep learning model for multi-class email threat classification within the **PhishGuard** system.

---

## 1. Overview & Task Definition

The model classifies cleaned email sequences into three categories:
* `0`: **Legitimate** (Benign email)
* `1`: **Spam** (Unsolicited commercial/promotional email)
* `2`: **Phishing** (Malicious social engineering / credential harvesting attempt)

### Dataset & Sequence Specifications
All preprocessing artifacts strictly follow the team's shared pipeline (`preprocess.py` & `config.json`):
* **Vocabulary Size (`vocab_size`):** `50,000` (`0 = PAD`, `1 = OOV`, `2+ = tokens`)
* **Sequence Length (`max_len`):** `560` (post-padded and post-truncated)
* **Dataset Splits:**
  * Training Set: `64,054` samples
  * Validation Set: `13,460` samples
  * Testing Set: `13,457` samples (evaluated once at final stage)
* **Class Weights:** `{0: 0.6147, 1: 1.0142, 2: 2.5818}`

---

## 2. Model Architecture (`PhishGuardLSTM`)

Built with **PyTorch**, the network is designed to handle long sequences (`max_len = 560`) without wasting computation on post-padding zeros or suffering from vocabulary overfitting:

1. **Embedding Layer:** `nn.Embedding(50000, 128, padding_idx=0)` — maps token IDs to 128-dimensional dense vectors while keeping the `PAD` vector fixed at zero.
2. **Spatial Dropout:** `nn.Dropout1d(0.3)` — drops entire embedding feature channels across sequence steps to prevent memorization of rare vocabulary words.
3. **Packed Sequence Processing:** Uses `pack_padded_sequence` and `pad_packed_sequence` so the recurrent layers process only actual email lengths and ignore trailing `0` padding.
4. **Stacked Unidirectional LSTM:** 2-layer `nn.LSTM` (`hidden_size = 128`, `dropout = 0.3`, `bidirectional = False`) capturing sequential context from email subject to body.
5. **Dual Feature Aggregation:** Concatenates the final valid hidden state (`h_n[-1]`) with a masked mean-pooling representation across all non-padding time steps (`256` features total).
6. **Classification Head:** `LayerNorm(256)` $\rightarrow$ `Dropout(0.4)` $\rightarrow$ `Linear(256, 64)` $\rightarrow$ `GELU` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Linear(64, 3)` outputting raw logits.

---

## 3. Directory Structure

```text
PhishGuard_Model_Ready_Data/
├── models/
│   ├── lstm_best.pt              # Saved best model checkpoint (weights + metadata)
│   ├── lstm_history.json         # Epoch-by-epoch training/validation metrics & LR logs
│   └── lstm_test_metrics.json    # Final test set classification report & confusion matrix
├── train_lstm_pytorch.py         # Full training pipeline with Callbacks & final evaluation
├── inference_lstm.py             # Production inference wrapper (LSTMInferenceEngine)
├── test_my_emails.py             # Interactive CLI script to test real emails locally
├── preprocess.py                 # Shared team data loader & text preprocessing utilities
├── clean_text.py                 # Raw email text cleaning logic
├── config.json                   # Shared vocabulary, sequence length, and class weight config
├── tokenizer.json                # Word-to-index mapping fitted on training data
├── requirements.txt              # Lightweight inference dependencies (Backend / Docker)
├── requirements-train.txt        # Full training & evaluation dependencies
└── README_LSTM.md                # Model documentation (this file)
```

---

## 4. Environment Setup & Installation

### A. Local GPU Training Environment (NVIDIA CUDA)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-train.txt
```

### B. Production / Docker CPU-Only Inference Environment
```bash
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt
```

---

## 5. Training & Callbacks Configuration

Training is executed via:
```bash
python train_lstm_pytorch.py
```

### Training Hyperparameters & Regularization
* **Loss Function:** `nn.CrossEntropyLoss(weight=class_weights)` to penalize misclassification of minority `Phishing` emails.
* **Optimizer:** `AdamW(lr=1e-3, weight_decay=1e-4)` with gradient norm clipping (`max_norm=1.0`).
* **Batch Size:** `64` (training), `128` (validation/testing).
* **Callbacks Implemented:**
  * **`ModelCheckpoint`:** Monitors `val_macro_f1` (`mode="max"`) and saves the best checkpoint to `models/lstm_best.pt`.
  * **`ReduceLROnPlateau`:** Halves the learning rate (`factor=0.5`, `min_lr=1e-5`) if `val_macro_f1` plateaus for `2` consecutive epochs.
  * **`EarlyStopping`:** Halts training after `4` epochs without improvement (`min_delta=1e-4`) and automatically restores the best model weights.

---

## 6. Evaluation Results

Training converged at **Epoch 4** (`Val Accuracy: 90.59%`, `Val Macro-F1: 0.8325`), with early stopping triggered at **Epoch 8**. The best checkpoint was evaluated once on the unseen test split (`13,457` samples):

### Overall Performance
* **Test Accuracy:** `90.03%` (`0.9003`)
* **Test Macro-F1:** `0.8193`
* **Test Weighted-F1:** `0.8955`

### Per-Class Classification Report
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Legitimate (0)** | `0.9875` | `0.9711` | `0.9792` | `7,428` |
| **Spam (1)** | `0.8045` | `0.9353` | `0.8650` | `4,284` |
| **Phishing (2)** | `0.7637` | `0.5129` | `0.6136` | `1,745` |
| **Macro Avg** | **`0.8519`** | **`0.8064`** | **`0.8193`** | **`13,457`** |

### Test Confusion Matrix
Rows represent true labels; columns represent predicted labels (`[Legitimate, Spam, Phishing]`):

```text
[[7213,  150,   65],   # True Legitimate
 [  65, 4007,  212],   # True Spam
 [  26,  824,  895]]   # True Phishing
```

**Security Analysis:**
* Only **`26` out of `1,745` phishing emails (`1.49%`)** were misclassified as `Legitimate`, providing strong protection against malicious emails reaching a user's safe inbox.
* The primary source of `Phishing` false negatives (`824` samples) is overlap with the `Spam` class due to shared urgency and promotional vocabulary.

---

## 7. Integration & Usage (For `DL 4` & Backend Team)

### Programmatic Inference (`inference_lstm.py`)
```python
from inference_lstm import LSTMInferenceEngine

engine = LSTMInferenceEngine(
    model_path="models/lstm_best.pt",
    config_path="config.json",
    tokenizer_path="tokenizer.json",
    phishing_boost=1.0  # Optional validation-calibrated multiplier
)

email_text = "Subject: Urgent Account Verification\nPlease confirm your credentials immediately."
result = engine.predict(email_text)
print(result)
```

### Interactive Local Testing
To manually test raw emails via the command line:
```bash
python test_my_emails.py
```
Paste the email subject and body, type `END` on a new line, and press `Enter`.