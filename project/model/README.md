# PhishGuard Model Directory

This directory is reserved for the trained **LSTM Deep Learning model** and its accompanying preprocessing artifacts (to be provided by Mohamed Shaker).

## Files Required for Real Model Integration

When the LSTM model is ready, place the trained artifacts here:

1. **Trained Keras Model (`.keras`)**  
   Example: `model/phishguard_lstm.keras`
2. **Saved Tokenizer File**  
   Example: `model/tokenizer.pkl` or `model/tokenizer.json` (depending on how the tokenizer was exported during training, unless tokenization is embedded via a Keras `TextVectorization` layer inside the `.keras` file).
3. **Training Integration Details (to confirm from training code — do not guess):**
   - Exact text preprocessing steps (lowercasing, HTML/URL removal, regex cleaning, etc.)
   - Tokenizer serialization format and loading method
   - Sequence `maxlen`, `padding` (`'pre'`/`'post'`), and `truncating` settings
   - Output layer format (sigmoid vs. 2-class softmax) and exact class mapping (`Phishing` vs. `Legitimate`)

## Where Integration Happens

Once these files are placed in `model/`, update only `utils/prediction.py`:
- Implement `_predict_with_lstm_model(email_text)`
- Set `USE_REAL_MODEL = True`
- Add `tensorflow` (or `keras`) to `requirements.txt` before deploying on EC2.
