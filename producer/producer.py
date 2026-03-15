import os
import time
import json
import uuid
import logging
import requests
from datetime import datetime, timezone

from confluent_kafka import Producer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

FINNHUB_API_KEY   = os.getenv("FINNHUB_API_KEY", "")
BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")
TICKERS           = os.getenv("TICKERS", "AAPL,GOOGL,MSFT,NVDA,AMZN").split(",")
POLL_INTERVAL_SEC = int(os.getenv("POLL_INTERVAL_SEC", "300"))
TOPIC_OHLCV       = os.getenv("TOPIC_OHLCV", "stocks-ohlcv")
TOPIC_NEWS        = os.getenv("TOPIC_NEWS",  "stocks-news")

FINNHUB_BASE      = "https://finnhub.io/api/v1"
HEADERS           = {"X-Finnhub-Token": FINNHUB_API_KEY}

if not FINNHUB_API_KEY:
    raise RuntimeError("FINNHUB_API_KEY is not set — check your .env file")

# ── Kafka setup ───────────────────────────────────────────────────────────────

producer = Producer({
    "bootstrap.servers": BOOTSTRAP_SERVERS,
    "client.id": "stock-producer",
    "acks": "all",
})

def delivery_report(err, msg):
    if err:
        log.error("Delivery failed [%s]: %s", msg.topic(), err)
    else:
        log.info("Delivered → topic=%s partition=%d offset=%d",
                 msg.topic(), msg.partition(), msg.offset())

# ── Fetch helpers ─────────────────────────────────────────────────────────────

def fetch_ohlcv(ticker: str) -> dict | None:
    """Fetch latest quote from Finnhub."""
    try:
        r = requests.get(
            f"{FINNHUB_BASE}/quote",
            headers=HEADERS,
            params={"symbol": ticker},
            timeout=10
        )
        r.raise_for_status()
        data = r.json()

        # Finnhub returns 0 for all fields when market is closed
        if data.get("c", 0) == 0:
            log.warning("OHLCV empty for %s (market may be closed)", ticker)
            return None

        return {
            "event_id":  str(uuid.uuid4()),
            "ticker":    ticker,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "open":      data["o"],   # open
            "high":      data["h"],   # high
            "low":       data["l"],   # low
            "close":     data["c"],   # current price
            "prev_close": data["pc"], # previous close
            "change":    data["d"],   # change
            "change_pct": data["dp"], # change percent
            "volume":    0,           # not in basic quote endpoint
        }
    except Exception as e:
        log.warning("OHLCV fetch failed for %s: %s", ticker, e)
        return None


def fetch_news(ticker: str) -> list[dict]:
    """Fetch latest company news from Finnhub."""
    try:
        from datetime import date, timedelta
        today = date.today().isoformat()
        week_ago = (date.today() - timedelta(days=7)).isoformat()

        r = requests.get(
            f"{FINNHUB_BASE}/company-news",
            headers=HEADERS,
            params={"symbol": ticker, "from": week_ago, "to": today},
            timeout=10
        )
        r.raise_for_status()
        articles = r.json()[:5]  # cap at 5

        records = []
        for item in articles:
            records.append({
                "event_id":   str(uuid.uuid4()),
                "ticker":     ticker,
                "timestamp":  datetime.now(timezone.utc).isoformat(),
                "article_id": str(item.get("id", "")),
                "title":      item.get("headline", ""),
                "publisher":  item.get("source", ""),
                "link":       item.get("url", ""),
                "summary":    item.get("summary", "")[:300],
                "published":  item.get("datetime", 0),
            })
        return records
    except Exception as e:
        log.warning("News fetch failed for %s: %s", ticker, e)
        return []

# ── Publish ───────────────────────────────────────────────────────────────────

def publish(topic: str, key: str, payload: dict):
    producer.produce(
        topic=topic,
        key=key,
        value=json.dumps(payload).encode("utf-8"),
        callback=delivery_report,
    )

# ── Main loop ─────────────────────────────────────────────────────────────────

def run():
    log.info("Starting stock producer")
    log.info("Kafka broker : %s", BOOTSTRAP_SERVERS)
    log.info("Tickers      : %s", TICKERS)
    log.info("Poll interval: %ds", POLL_INTERVAL_SEC)

    seen_article_ids: set[str] = set()

    while True:
        for ticker in TICKERS:
            # OHLCV
            ohlcv = fetch_ohlcv(ticker)
            if ohlcv:
                publish(TOPIC_OHLCV, ticker, ohlcv)
                log.info("OHLCV  %s close=%.4f change=%.2f%%",
                         ticker, ohlcv["close"], ohlcv["change_pct"])

            time.sleep(1)  # 1s between requests — well within 60 req/min free tier

            # News
            articles = fetch_news(ticker)
            new_count = 0
            for article in articles:
                if article["article_id"] not in seen_article_ids:
                    seen_article_ids.add(article["article_id"])
                    publish(TOPIC_NEWS, ticker, article)
                    new_count += 1
            log.info("NEWS   %s — %d new articles", ticker, new_count)

            time.sleep(1)

        producer.flush()
        log.info("Poll complete. Sleeping %ds...", POLL_INTERVAL_SEC)
        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    run()