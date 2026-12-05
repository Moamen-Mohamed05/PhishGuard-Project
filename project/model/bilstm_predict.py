
import torch
import torch.nn as nn
import json
import numpy as np
from pathlib import Path

from preprocess import text_to_model_input, LABELS


# Model Architecture
class BiLSTMModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, dropout):
        super(BiLSTMModel, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        output, (hidden, cell) = self.lstm(embedded)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat((forward_hidden, backward_hidden), dim=1)
        combined = self.dropout(combined)

        output = self.fc(combined)
        return output


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load Configuration
HERE = Path(__file__).resolve().parent

with open(HERE / "config.json", "r", encoding="utf-8") as f:
    config = json.load(f)


# Load Model
model = BiLSTMModel(
    vocab_size=config["vocab_size"],
    embedding_dim=128,
    hidden_dim=64,
    num_classes=config["num_classes"],
    dropout=0.4
)

model.load_state_dict(
    torch.load(
        HERE / "best_bilstm_model.pth",
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)
model.eval()


# Predict Email
def predict_email(raw_email):

    input_data = text_to_model_input(raw_email)

    input_tensor = torch.tensor(
        input_data,
        dtype=torch.long
    ).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_class = int(torch.argmax(probabilities).item())

    label = LABELS[predicted_class]

    scores = {
        LABELS[i]: round(float(probabilities[i].item()), 4)
        for i in range(len(LABELS))
    }

    return label, scores
