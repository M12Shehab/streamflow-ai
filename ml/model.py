import torch
import torch.nn as nn


class StockLSTM(nn.Module):
    """
    LSTM model for stock price regression.
    Input:  (batch, seq_len, n_features)
    Output: (batch, 1) — predicted next close price
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        lstm_out, _ = self.lstm(x)
        # take last timestep output
        last = lstm_out[:, -1, :]
        last = self.dropout(last)
        return self.head(last).squeeze(-1)
