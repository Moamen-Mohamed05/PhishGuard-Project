# BiLSTM Model Ingredients

## Required Libraries

| Library | Version | Purpose |
|---|---|---|
| PyTorch | 2.6.0 | Building and loading the BiLSTM model |
| NumPy | 2.5.4 | Numerical operations |
| BeautifulSoup4 | 4.15.0 | HTML cleaning during text preprocessing |

## Required Files

| File | Purpose |
|---|---|
| `best_bilstm_model.pth` | Trained model weights |
| `config.json` | Model configuration and label mapping |
| `tokenizer.json` | Vocabulary and word-to-index mapping |
| `predict.py` | Loads the model and makes predictions |
| `preprocess.py` | Converts email text into model input |
| `clean_text.py` | Cleans email text |

## Model Components

- Embedding Layer
- Bidirectional LSTM Layer
- Dropout Layer
- Fully Connected Layer

## Input

Raw email text.

## Output

- Legitimate
- Spam
- Phishing

Each prediction also includes a probability score for the three classes.