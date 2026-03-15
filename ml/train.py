import os
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from dataset import StockSequenceDataset, FEATURE_COLS, load_parquet_from_hdfs
from model import StockLSTM

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

HDFS_FEATURES  = os.getenv("HDFS_FEATURES", "hdfs://namenode:8020/data/stocks/features")
LOCAL_FEATURES = os.getenv("LOCAL_FEATURES", "./data/features")   # fallback for local dev
MODEL_OUTPUT   = os.getenv("MODEL_OUTPUT",   "./models/stock_lstm.pt")

SEQ_LEN        = int(os.getenv("SEQ_LEN",    "10"))
HIDDEN_SIZE    = int(os.getenv("HIDDEN_SIZE", "64"))
NUM_LAYERS     = int(os.getenv("NUM_LAYERS",  "2"))
DROPOUT        = float(os.getenv("DROPOUT",   "0.2"))
BATCH_SIZE     = int(os.getenv("BATCH_SIZE",  "32"))
EPOCHS         = int(os.getenv("EPOCHS",      "50"))
LR             = float(os.getenv("LR",        "0.001"))
TRAIN_SPLIT    = float(os.getenv("TRAIN_SPLIT","0.8"))

# ── Data loading ──────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """Try HDFS first, fall back to local Parquet."""
    try:
        log.info("Loading features from HDFS: %s", HDFS_FEATURES)
        df = load_parquet_from_hdfs(HDFS_FEATURES)
        log.info("Loaded %d rows from HDFS", len(df))
        return df
    except Exception as e:
        log.warning("HDFS load failed (%s), trying local path: %s", e, LOCAL_FEATURES)

    if os.path.exists(LOCAL_FEATURES):
        df = pd.read_parquet(LOCAL_FEATURES)
        log.info("Loaded %d rows from local path", len(df))
        return df

    raise RuntimeError(
        "No data found. Run the Spark transform first, or set LOCAL_FEATURES "
        "to a local Parquet directory."
    )

# ── Training ──────────────────────────────────────────────────────────────────

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # Load and prepare dataset
    df = load_data()
    log.info("Building sequence dataset (seq_len=%d)...", SEQ_LEN)
    dataset = StockSequenceDataset(df, seq_len=SEQ_LEN, feature_cols=FEATURE_COLS)
    log.info("Total sequences: %d", len(dataset))

    if len(dataset) == 0:
        raise RuntimeError(
            "No sequences built — not enough data. "
            f"Need at least {SEQ_LEN + 1} rows per ticker. "
            "Let the producer run longer to accumulate more data."
        )

    # Train/val split
    n_train = int(len(dataset) * TRAIN_SPLIT)
    n_val   = len(dataset) - n_train
    train_ds, val_ds = random_split(dataset, [n_train, n_val])
    log.info("Train: %d  Val: %d", n_train, n_val)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    # Model
    model = StockLSTM(
        input_size=len(FEATURE_COLS),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)
    log.info("Model parameters: %d", sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, verbose=True
    )

    best_val_loss = float("inf")
    os.makedirs(os.path.dirname(MODEL_OUTPUT) or ".", exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        # ── Train
        model.train()
        train_losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # ── Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_losses.append(criterion(pred, y).item())

        train_loss = np.mean(train_losses)
        val_loss   = np.mean(val_losses)
        scheduler.step(val_loss)

        log.info("Epoch %3d/%d  train_loss=%.4f  val_loss=%.4f",
                 epoch, EPOCHS, train_loss, val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "val_loss":     val_loss,
                "feature_cols": FEATURE_COLS,
                "seq_len":      SEQ_LEN,
                "hidden_size":  HIDDEN_SIZE,
                "num_layers":   NUM_LAYERS,
            }, MODEL_OUTPUT)
            log.info("  ✓ Saved best model (val_loss=%.4f)", val_loss)

    log.info("Training complete. Best val_loss=%.4f", best_val_loss)
    log.info("Model saved to: %s", MODEL_OUTPUT)


if __name__ == "__main__":
    train()
