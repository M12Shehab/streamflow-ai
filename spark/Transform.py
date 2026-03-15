import logging
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType, StringType

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

HDFS_BASE      = "hdfs://namenode:8020"
RAW_OHLCV      = f"{HDFS_BASE}/data/stocks/ohlcv/stocks-ohlcv"
RAW_NEWS       = f"{HDFS_BASE}/data/stocks/news/stocks-news"
OUT_FEATURES   = f"{HDFS_BASE}/data/stocks/features"
OUT_NEWS_CLEAN = f"{HDFS_BASE}/data/stocks/news_clean"

# ── Spark session ─────────────────────────────────────────────────────────────

def get_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("streamflow-ai-transform")
        .master("spark://spark-master:7077")
        .config("spark.hadoop.fs.defaultFS", "hdfs://namenode:8020")
        .getOrCreate()
    )

# ── OHLCV Transform ───────────────────────────────────────────────────────────

def transform_ohlcv(spark: SparkSession):
    log.info("Reading raw OHLCV from HDFS...")
    df = spark.read.json(RAW_OHLCV)
    log.info("Raw OHLCV rows: %d", df.count())
    df.printSchema()

    # ── 1. Deduplicate
    df = df.dropDuplicates(["ticker", "timestamp"])

    # ── 2. Cast and clean
    df = (
        df
        .withColumn("timestamp",  F.to_timestamp("timestamp"))
        .withColumn("close",      F.col("close").cast(DoubleType()))
        .withColumn("open",       F.col("open").cast(DoubleType()))
        .withColumn("high",       F.col("high").cast(DoubleType()))
        .withColumn("low",        F.col("low").cast(DoubleType()))
        .withColumn("change_pct", F.col("change_pct").cast(DoubleType()))
        .withColumn("ticker",     F.col("ticker").cast(StringType()))
        .filter(F.col("close") > 0)
        .filter(F.col("ticker").isNotNull())
    )

    # ── 3. Feature engineering
    w = Window.partitionBy("ticker").orderBy("timestamp")

    df = (
        df
        .withColumn("close_lag1",   F.lag("close", 1).over(w))
        .withColumn("close_lag2",   F.lag("close", 2).over(w))
        .withColumn("close_lag3",   F.lag("close", 3).over(w))
        .withColumn("return_1",
            (F.col("close") - F.col("close_lag1")) / F.col("close_lag1"))
        .withColumn("ma5",
            F.avg("close").over(w.rowsBetween(-4, 0)))
        .withColumn("ma10",
            F.avg("close").over(w.rowsBetween(-9, 0)))
        .withColumn("volatility5",
            F.stddev("close").over(w.rowsBetween(-4, 0)))
        .withColumn("close_to_ma5",
            F.col("close") / F.col("ma5"))
        .withColumn("hl_range",
            (F.col("high") - F.col("low")) / F.col("close"))
        .withColumn("hour",      F.hour("timestamp"))
        .withColumn("dayofweek", F.dayofweek("timestamp"))
        .withColumn("month",     F.month("timestamp"))
    )

    # ── 4. Drop rows with nulls from lag startup
    df = df.dropna(subset=["close_lag1", "return_1", "ma5"])

    # ── 5. Write features as Parquet partitioned by ticker
    log.info("Writing OHLCV features to HDFS...")
    (
        df.write
        .mode("overwrite")
        .partitionBy("ticker")
        .parquet(OUT_FEATURES)
    )

    count = df.count()
    log.info("OHLCV features written — %d rows across %d tickers",
             count, df.select("ticker").distinct().count())


# ── News Transform ────────────────────────────────────────────────────────────

def transform_news(spark: SparkSession):
    log.info("Reading raw news from HDFS...")
    df = spark.read.json(RAW_NEWS)
    log.info("Raw news rows: %d", df.count())

    # ── 1. Deduplicate
    df = df.dropDuplicates(["article_id"])

    # ── 2. Clean
    df = (
        df
        .withColumn("timestamp", F.to_timestamp("timestamp"))
        .filter(F.col("title").isNotNull())
        .filter(F.length(F.col("title")) > 5)
        .filter(F.col("ticker").isNotNull())
    )

    # ── 3. Add date parts
    df = (
        df
        .withColumn("year",  F.year("timestamp"))
        .withColumn("month", F.month("timestamp"))
        .withColumn("day",   F.dayofmonth("timestamp"))
    )

    # ── 4. Write clean news as Parquet
    log.info("Writing clean news to HDFS...")
    (
        df.write
        .mode("overwrite")
        .partitionBy("ticker", "year", "month")
        .parquet(OUT_NEWS_CLEAN)
    )

    count = df.count()
    log.info("News clean written — %d articles", count)


# ── Entry point ───────────────────────────────────────────────────────────────

def run():
    spark = get_spark()
    log.info("Spark version: %s", spark.version)

    try:
        transform_ohlcv(spark)
    except Exception as e:
        log.error("OHLCV transform failed: %s", e)

    try:
        transform_news(spark)
    except Exception as e:
        log.error("News transform failed: %s", e)

    spark.stop()
    log.info("Transform complete.")


if __name__ == "__main__":
    run()