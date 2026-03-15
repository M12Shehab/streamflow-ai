import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


FEATURE_COLS = [
    "open", "high", "low", "close",
    "change_pct", "prev_close",
    "close_lag1", "close_lag2", "close_lag3",
    "return_1",
    "ma5", "ma10",
    "volatility5",
    "close_to_ma5",
    "hl_range",
    "hour", "dayofweek", "month",
]

TARGET_COL = "close"


def load_parquet_from_hdfs(hdfs_path: str, ticker: str = None) -> pd.DataFrame:
    """
    Load Parquet features from HDFS using hdfs CLI inside the namenode container,
    or directly if running locally with PyArrow + HDFS configured.
    Falls back to local path for development.
    """
    try:
        import pyarrow.parquet as pq
        import pyarrow.fs as fs

        hdfs = fs.HadoopFileSystem("namenode", port=8020)
        dataset = pq.ParquetDataset(
            hdfs_path.replace("hdfs://namenode:8020", ""),
            filesystem=hdfs,
            filters=[("ticker", "=", ticker)] if ticker else None
        )
        return dataset.read_pandas().to_pandas()

    except Exception as e:
        raise RuntimeError(f"Failed to read from HDFS: {e}")


class StockSequenceDataset(Dataset):
    """
    Sliding window dataset for LSTM training.
    Each sample is a sequence of `seq_len` timesteps → predict next close price.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        seq_len: int = 10,
        feature_cols: list = None,
        target_col: str = TARGET_COL,
    ):
        self.seq_len = seq_len
        self.feature_cols = feature_cols or FEATURE_COLS
        self.target_col = target_col

        # Sort by ticker and timestamp
        df = df.sort_values(["ticker", "timestamp"]).reset_index(drop=True)

        self.sequences = []
        self.targets = []

        # Build sequences per ticker to avoid cross-ticker sequences
        for ticker, group in df.groupby("ticker", observed=True):
            group = group.reset_index(drop=True)
            features = group[self.feature_cols].values.astype(np.float32)
            targets = group[self.target_col].values.astype(np.float32)

            # Normalize features per ticker (min-max)
            mins = features.min(axis=0)
            maxs = features.max(axis=0)
            ranges = np.where(maxs - mins == 0, 1, maxs - mins)
            features = (features - mins) / ranges

            # Replace any remaining NaNs with 0 after normalization
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

            for i in range(len(group) - seq_len):
                self.sequences.append(features[i: i + seq_len])
                self.targets.append(targets[i + seq_len])

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        import torch
        x = torch.tensor(self.sequences[idx], dtype=torch.float32)
        y = torch.tensor(self.targets[idx], dtype=torch.float32)
        return x, y