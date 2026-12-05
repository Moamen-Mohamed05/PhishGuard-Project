# PhishGuard – BiLSTM Model

## What I Did

1. Loaded the prepared training, validation, and test datasets.
2. Built a BiLSTM model using PyTorch.
3. Trained the model using the prepared dataset.
4. Saved the best model weights in `best_bilstm_model.pth`.
5. Evaluated the model using the test dataset.
6. Prepared `predict.py` to load the trained model and make predictions on new emails.

## Model Architecture

- Embedding Layer (128 dimensions)
- Bidirectional LSTM (64 hidden units)
- Dropout (0.4)
- Fully Connected Layer (3 output classes)

## Files

| File | Description |
|---|---|
| `best_bilstm_model.pth` | Trained model weights |
| `predict.py` | Loads the model and predicts email classes |
| `preprocess.py` | Prepares email text for prediction |
| `clean_text.py` | Text cleaning code |
| `tokenizer.json` | Word-to-index mapping |
| `config.json` | Model settings and class labels |
| `BILSTM1.ipynb` | Training and evaluation notebook |
| `bilstm_results.json` | Evaluation results |
| `requirements.txt` | Required libraries |

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Use

```python
from predict import predict_email

email = "Your email text goes here"

label, probabilities = predict_email(email)

print("Predicted Class:", label)
print("Probabilities:", probabilities)
```

The model returns one of three classes:

- Legitimate
- Spam
- Phishing