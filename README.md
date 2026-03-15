# streamflow-ai

> A production-grade real-time stock market data pipeline with end-to-end ML — from live market data ingestion to LSTM price forecasting.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![Apache Kafka](https://img.shields.io/badge/Apache%20Kafka-KRaft-black)](https://kafka.apache.org/)
[![Apache Hadoop](https://img.shields.io/badge/Apache%20Hadoop-3.3.6-yellow)](https://hadoop.apache.org/)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.1-orange)](https://spark.apache.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-red)](https://pytorch.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue)](https://www.docker.com/)

---

## Overview

**streamflow-ai** is a fully containerized, real-time data engineering and machine learning pipeline inspired by production systems used in fintech and quantitative trading. It demonstrates the complete data lifecycle from live API ingestion, through distributed streaming and storage, to feature engineering and deep learning model training.

The pipeline collects real-time stock prices and news from five major tickers (AAPL, GOOGL, MSFT, NVDA, AMZN), streams them through Apache Kafka, persists them to a Hadoop Distributed File System (HDFS), transforms them with PySpark, and trains an LSTM neural network to forecast the next closing price.

---

## Architecture

```
FINNHUB API  (real-time prices + news)
      |
      v
[ producer.py ]  Python — polls every 5 min, publishes JSON messages
      |
      v
[ APACHE KAFKA - KRaft Mode ]
  Topic: stocks-ohlcv   (5 partitions, keyed by ticker, 7-day retention)
  Topic: stocks-news    (5 partitions, keyed by ticker, 7-day retention)
  Schema Registry       (schema versioning)
  Kafka UI              (real-time monitoring)
      |
      v  Kafka Connect HDFS3 Sink (automatic, no consumer code)
      |
[ APACHE HDFS ]
  /data/stocks/ohlcv/year=YYYY/month=MM/day=DD/hour=HH/*.json   (raw)
  /data/stocks/news/year=YYYY/month=MM/day=DD/*.json             (raw)
  /data/stocks/features/ticker=XXXX/part-*.snappy.parquet        (engineered)
  /data/stocks/news_clean/ticker=XXXX/year=YYYY/month=MM/*.parquet
      |
      v  spark-submit (batch, on-demand)
      |
[ PYSPARK TRANSFORM ]
  spark/transform.py
  Read raw JSON -> deduplicate -> cast types -> engineer features
  Write clean Parquet back to HDFS
      |
      v  python train.py
      |
[ PYTORCH LSTM ]
  StockSequenceDataset (sliding window, seq_len=10)
  LSTM (2 layers, hidden=64) -> next close price regression
  Best checkpoint saved to ml/models/stock_lstm.pt
```

---

## Why Each Technology Was Chosen

### Apache Kafka (KRaft mode)
Kafka is the backbone of the streaming layer. It decouples the producer from all downstream consumers — if the HDFS writer is slow or restarting, messages are safely buffered without any data loss. Running in KRaft mode (no Zookeeper) reflects the modern Kafka architecture used in production since Kafka 3.x.

Messages are keyed by ticker symbol, which guarantees that all messages for a given stock always land on the same partition — preserving ordering per ticker, which is critical for time-series analysis.

### Kafka Connect (HDFS3 Sink)
Rather than writing a custom consumer to move data from Kafka to HDFS, Kafka Connect handles this automatically through configuration. The connector reads from Kafka, batches messages, and writes partitioned files to HDFS with zero application code. This is the standard pattern in production data lakes.

### Apache Hadoop HDFS
HDFS provides durable, distributed storage. Data is written in a Hive-compatible partition layout (year/month/day/hour) which allows downstream tools like Spark to perform partition pruning — reading only the files relevant to a time window rather than scanning the entire dataset.

### Apache Spark (PySpark)
PySpark handles the batch transform layer. It reads raw JSON, applies deduplication and type casting, and computes features using window functions (lag prices, rolling averages, volatility). Output is written as Parquet with Snappy compression for fast columnar reads by the ML layer.

### PyTorch LSTM
Stock prices are a time series where each price depends on recent history. An LSTM (Long Short-Term Memory) network is well-suited for this because it maintains a hidden state across timesteps, learning temporal dependencies. The model takes a sliding window of 10 timesteps and predicts the next closing price.

---

## Feature Engineering (Spark)

| Feature | Description |
|---|---|
| close_lag1, close_lag2, close_lag3 | Lagged closing prices (t-1, t-2, t-3) |
| return_1 | 1-period return: (close - lag1) / lag1 |
| ma5, ma10 | Simple moving averages over 5 and 10 periods |
| volatility5 | Rolling standard deviation over 5 periods |
| close_to_ma5 | Price relative to MA5 — momentum indicator |
| hl_range | (high - low) / close — intraday range |
| hour, dayofweek, month | Calendar features for time-of-day patterns |

---

## ML Model

```
Input: (batch, seq_len=10, features=18)
         |
LSTM(input=18, hidden=64, layers=2, dropout=0.2)
         |
Last timestep -> Dropout(0.2)
         |
Linear(64 -> 32) + ReLU
         |
Linear(32 -> 1)
         |
Output: predicted next close price
```

Training configuration:
- Optimizer: Adam (lr=0.001)
- Loss: Mean Squared Error
- Scheduler: ReduceLROnPlateau (patience=5, factor=0.5)
- Gradient clipping: max_norm=1.0
- Best model checkpoint saved automatically

---

## Services

| Service | Image | Port | Purpose |
|---|---|---|---|
| Kafka (KRaft) | confluentinc/cp-kafka:7.8.3 | 9092 | Message broker |
| Schema Registry | confluentinc/cp-schema-registry:7.8.3 | 8081 | Schema management |
| Kafka Connect | confluentinc/cp-kafka-connect:7.8.3 | 8083 | HDFS sink connector |
| Kafka UI | provectuslabs/kafka-ui | 8080 | Monitoring dashboard |
| HDFS NameNode | apache/hadoop:3.3.6 | 9870 | Filesystem metadata |
| HDFS DataNode | apache/hadoop:3.3.6 | 9864 | Block storage |
| Spark Master | apache/spark:3.5.1-python3 | 8090 | Job coordinator |
| Spark Worker | apache/spark:3.5.1-python3 | — | Job executor |

---

## Project Structure

```
streamflow-ai/
|-- docker-compose.yaml          # Full stack orchestration
|-- register_connectors.py       # Auto-registers Kafka Connect sinks
|-- .env.example                 # Environment variable template
|-- .gitignore
|-- README.md
|-- hadoop/
|   |-- hadoop.env               # Shared Hadoop environment
|   |-- core-site.xml            # HDFS cluster address
|   `-- hdfs-site.xml            # Storage directories
|-- kafka-connect/
|   |-- hdfs-sink-ohlcv.json     # OHLCV sink connector config
|   `-- hdfs-sink-news.json      # News sink connector config
|-- producer/
|   |-- Dockerfile
|   |-- producer.py              # Finnhub -> Kafka publisher
|   `-- requirements.txt
|-- spark/
|   `-- transform.py             # PySpark ETL job
`-- ml/
    |-- dataset.py               # PyTorch sliding-window dataset
    |-- model.py                 # LSTM architecture
    |-- train.py                 # Training loop + checkpointing
    `-- requirements.txt
```

---

## Quick Start

### Prerequisites
- Docker Desktop (with WSL2 backend on Windows)
- Python 3.11+
- Free Finnhub API key from finnhub.io

### 1. Clone and configure

```bash
git clone https://github.com/M12Shehab/streamflow-ai.git
cd streamflow-ai
cp .env.example .env
# Add your FINNHUB_API_KEY to .env
```

### 2. Start all services

```bash
docker compose up -d
```

Services start in dependency order. kafka-init creates topics then exits. connect-init waits for the HDFS plugin to install then registers both connectors automatically.

### 3. Verify the pipeline

```bash
# Kafka UI — watch messages flow in real time
open http://localhost:8080

# HDFS UI — browse the data lake
open http://localhost:9870

# Check data landing in HDFS
docker exec namenode hdfs dfs -ls -R /data/stocks/
```

### 4. Run Spark transform

After data has accumulated in HDFS:

```bash
docker compose --profile transform up spark-submit
docker logs spark-submit --follow
```

### 5. Train the LSTM model

#### Option A — Read directly from HDFS

When JAVA_HOME and HADOOP_HOME are configured, PyArrow connects to HDFS directly:

```bash
cd ml
python -m venv env_ml
source env_ml/bin/activate
pip install -r requirements.txt

export HDFS_FEATURES=hdfs://namenode:8020/data/stocks/features
python train.py
```

The load_parquet_from_hdfs() function in dataset.py uses pyarrow.fs.HadoopFileSystem to read Parquet files directly from the NameNode without copying files locally.

#### Option B — Copy features locally first

```bash
docker exec namenode hdfs dfs -copyToLocal /data/stocks/features /tmp/features
docker cp namenode:/tmp/features ./ml/data/features

cd ml
python -m venv env_ml
source env_ml/bin/activate
pip install -r requirements.txt
python train.py
```

The training script automatically falls back to LOCAL_FEATURES if HDFS is unreachable.

---

## Monitoring

| Dashboard | URL | What to watch |
|---|---|---|
| Kafka UI | http://localhost:8080 | Topic message counts, consumer lag |
| HDFS NameNode | http://localhost:9870 | File system, datanode health |
| Spark Master | http://localhost:8090 | Job status, executor memory |
| Kafka Connect | http://localhost:8083/connectors | Connector status |

---

## Data Flow Summary

```
Every 5 minutes (continuous):
  Finnhub -> producer.py -> Kafka -> Kafka Connect -> HDFS raw JSON

On-demand (after market hours):
  spark-submit -> reads HDFS raw -> engineers features -> writes Parquet

On-demand (after transform):
  train.py -> reads Parquet features -> trains LSTM -> saves checkpoint
```

---

## Author

**Mohammed Shehab, PhD**
AI Engineer and Researcher | Applied Machine Learning
Concordia University, Montreal

[![GitHub](https://img.shields.io/badge/GitHub-M12Shehab-black)](https://github.com/M12Shehab)

---

## License

MIT License
