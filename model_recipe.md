# BiLSTM Model Recipe

## Model Configuration

| Parameter | Value |
|---|---:|
| Vocabulary Size | 50,000 |
| Maximum Sequence Length | 560 |
| Embedding Dimension | 128 |
| Hidden Dimension | 64 |
| Number of Classes | 3 |
| Dropout | 0.4 |
| Padding | Post |
| Truncating | Post |
| Padding ID | 0 |
| OOV ID | 1 |

## Model Architecture

1. **Embedding Layer**
   - Input: Tokenized email sequences
   - Output Dimension: 128

2. **Bidirectional LSTM**
   - Hidden Size: 64
   - Processes sequences in both forward and backward directions.

3. **Dropout Layer**
   - Dropout Rate: 0.4

4. **Fully Connected Layer**
   - Input Features: 128
   - Output Features: 3

## Output Classes

| Class ID | Label |
|---|---|
| 0 | Legitimate |
| 1 | Spam |
| 2 | Phishing |

## Model Input

- Input consists of tokenized email text.
- Each sequence is padded or truncated to 560 tokens.
- The tokenizer vocabulary contains 50,000 words.

## Model Output

The model returns:
- Predicted email class.
- Probability score for each class.

## Saved Model

`best_bilstm_model.pth`

The file contains the trained model weights.