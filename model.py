import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn

# LSTM MODEL
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# PREPARE DATA
def prepare_data(df):
    df['SMA'] = df['Close'].rolling(5).mean()
    df['EMA'] = df['Close'].ewm(span=5).mean()
    df = df.dropna()

    features = df[['Close', 'SMA', 'EMA']].values

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(features)

    return scaled, scaler

# RANDOM FOREST (feature importance)
def feature_selection(data):
    X = data[:-1]
    y = data[1:, 0]

    rf = RandomForestRegressor()
    rf.fit(X, y)

    return rf

# LSTM PREDICTION
def lstm_predict(data, scaler):
    seq_len = 5
    X = []

    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])

    if len(X) == 0:
        raise ValueError('Not enough data to build sequences for LSTM prediction')

    X = np.asarray(X, dtype=np.float32)
    X = torch.from_numpy(X)

    model = LSTMModel(input_size=data.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Train quickly (demo)
    targets = torch.from_numpy(data[seq_len:, 0].astype(np.float32))
    for epoch in range(10):
        optimizer.zero_grad()
        output = model(X).squeeze(-1)
        loss = criterion(output, targets)
        loss.backward()
        optimizer.step()

    # Predict next 7 days
    preds = []
    last_seq = data[-seq_len:]

    for _ in range(7):
        inp = torch.tensor(last_seq.reshape(1, seq_len, -1), dtype=torch.float32)
        pred = model(inp).item()

        preds.append(pred)

        new_row = np.append([pred], last_seq[-1][1:])
        last_seq = np.vstack([last_seq[1:], new_row])

    preds = scaler.inverse_transform(
        np.column_stack([preds, np.zeros((7, 2))])
    )[:, 0]

    return preds.tolist()