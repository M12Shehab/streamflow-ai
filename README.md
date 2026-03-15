# streamflow-ai

A production-style real-time stock market data pipeline with machine learning, built with Kafka, HDFS, Spark, and PyTorch.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![Apache Kafka](https://img.shields.io/badge/Apache%20Kafka-KRaft-black)](https://kafka.apache.org/)
[![Apache Hadoop](https://img.shields.io/badge/Apache%20Hadoop-3.3.6-yellow)](https://hadoop.apache.org/)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.1-orange)](https://spark.apache.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-red)](https://pytorch.org/)

---

## Architecture

```
Finnhub API (real-time stock prices + news)
        │
        ▼
┌─────────────────┐
│    Producer     │  Python — polls every 5 min
│  producer.py    │  publishes to Kafka topics
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│      Kafka      │  KRaft mode (no Zookeeper)
│  stocks-ohlcv   │  5 partitions, 7-day retention
│  stocks-news    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Kafka Connect  │  HDFS3 Sink Connector
│  hdfs-sink-*    │  JSON format, time-partitioned
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│               HDFS                  │  Apache Hadoop 3.3.6
│  /data/stocks/ohlcv/   (raw JSON)   │  NameNode + DataNode
│  /data/stocks/news/    (raw JSON)   │
│  /data/stocks/features/(Parquet)    │
│  /data/stocks/news_clean/(Parquet)  │
└────────┬────────────────────────────┘
         │
         ▼
┌─────────────────┐
│  PySpark        │  Batch transform (manual trigger)
│  transform.py   │  Feature engineering → Parquet
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  PyTorch LSTM   │  Next close price regression
│  train.py       │  seq_len=10, hidden=64, layers=2
└─────────────────┘
```

---

## Features Engineered (Spark)

| Feature | Description |
|---|---|
| `close_lag1/2/3` | Lagged close prices |
| `return_1` | 1-period return |
| `ma5`, `ma10` | Moving averages (5, 10 periods) |
| `volatility5` | Rolling std over 5 periods |
| `close_to_ma5` | Price relative to MA5 |
| `hl_range` | High-Low range normalized by close |
| `hour`, `dayofweek`, `month` | Time features |

---

## Services

| Service | Image | Port |
|---|---|---|
| Kafka (KRaft) | confluentinc/cp-kafka:7.8.3 | 9092 |
| Schema Registry | confluentinc/cp-schema-registry:7.8.3 | 8081 |
| Kafka Connect | confluentinc/cp-kafka-connect:7.8.3 | 8083 |
| Kafka UI | provectuslabs/kafka-ui | 8080 |
| HDFS NameNode | apache/hadoop:3.3.6 | 9870 |
| HDFS DataNode | apache/hadoop:3.3.6 | 9864 |
| Spark Master | apache/spark:3.5.1-python3 | 8090 |
| Spark Worker | apache/spark:3.5.1-python3 | — |

---

## Project Structure

```
streamflow-ai/
├── docker-compose.yaml
├── register_connectors.py
├── .env.example
├── .gitignore
├── hadoop/
│   ├── hadoop.env
│   ├── core-site.xml
│   └── hdfs-site.xml
├── kafka-connect/
│   ├── hdfs-sink-ohlcv.json
│   └── hdfs-sink-news.json
├── producer/
│   ├── Dockerfile
│   ├── producer.py
│   └── requirements.txt
├── spark/
│   └── transform.py
└── ml/
    ├── dataset.py
    ├── model.py
    ├── train.py
    └── requirements.txt
```

---

## Quick Start

### Prerequisites
- Docker Desktop
- Python 3.11+
- Finnhub API key (free at [finnhub.io](https://finnhub.io))

### 1. Clone and configure

```bash
git clone https://github.com/M12Shehab/streamflow-ai.git
cd streamflow-ai
cp .env.example .env
# Edit .env and add your FINNHUB_API_KEY
```

### 2. Start all services

```bash
docker compose up -d
```

### 3. Register HDFS sink connectors (auto via connect-init)

Connectors register automatically on startup. Verify:

```bash
curl http://localhost:8083/connectors?expand=status
```

### 4. Verify data is flowing

```bash
# Check Kafka topics
open http://localhost:8080

# Check HDFS
docker exec namenode hdfs dfs -ls -R /data/stocks/
```

### 5. Run Spark transform

```bash
docker compose --profile transform up spark-submit
```

### 6. Train PyTorch model

```bash
# Copy features locally first
docker exec namenode hdfs dfs -copyToLocal /data/stocks/features /tmp/features
docker cp namenode:/tmp/features ./ml/data/features

cd ml
python -m venv env_ml
.\env_ml\Scripts\activate   # Windows
# source env_ml/bin/activate  # Linux/Mac
pip install -r requirements.txt
python train.py
```

---

## UI Dashboards

| Dashboard | URL |
|---|---|
| Kafka UI | http://localhost:8080 |
| HDFS NameNode | http://localhost:9870 |
| Spark Master | http://localhost:8090 |
| Kafka Connect REST | http://localhost:8083 |

---

## Model

**Architecture:** 2-layer LSTM → Dropout → Linear head

**Task:** Predict next close price (regression) from 10-step sequences

**Note:** Model quality improves significantly with more data. Let the pipeline
run through market hours to accumulate sufficient OHLCV data before training.

---

## Known Limitations

- PyArrow cannot read directly from HDFS on Windows due to JVM path issues.
  Features must be copied locally before training (see Quick Start step 6).
- yfinance was replaced with Finnhub due to rate limiting on Yahoo Finance.
- OHLCV data is only available during market hours (Mon-Fri, 9:30-16:00 EST).

---

## Author

**Mohammed Shehab**
PhD in Applied Machine Learning — Concordia University

[![GitHub](https://img.shields.io/badge/GitHub-M12Shehab-black)](https://github.com/M12Shehab)

---

## License

MIT
