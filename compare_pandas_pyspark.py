"""Compare Pandas vs PySpark on 1M-row orders + products join and top-10 aggregation."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pyspark.sql.functions as F
from pyspark.sql import SparkSession

RAW_DIR = Path("data/raw")
ORDERS_PATH = RAW_DIR / "orders.parquet"
PRODUCTS_PATH = RAW_DIR / "products.parquet"


def run_pandas() -> tuple[pd.DataFrame, float]:
    t0 = time.perf_counter()
    orders = pd.read_parquet(ORDERS_PATH)
    products = pd.read_parquet(PRODUCTS_PATH)
    merged = orders.merge(products[["product_id", "price"]], on="product_id", how="inner")
    merged["revenue"] = merged["quantity"] * merged["price"]
    top = (
        merged.groupby("customer_id", as_index=False)["revenue"]
        .sum()
        .sort_values("revenue", ascending=False)
        .head(10)
    )
    return top, time.perf_counter() - t0


def run_pyspark() -> tuple[pd.DataFrame, float]:
    spark = (
        SparkSession.builder.appName("PandasVsPySpark")
        .master("local[8]")
        .config("spark.driver.memory", "8g")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        t0 = time.perf_counter()
        orders = spark.read.parquet(str(ORDERS_PATH))
        products = spark.read.parquet(str(PRODUCTS_PATH))
        top_spark = (
            orders.join(F.broadcast(products.select("product_id", "price")), "product_id", "inner")
            .withColumn("revenue", F.col("quantity") * F.col("price"))
            .groupBy("customer_id")
            .agg(F.round(F.sum("revenue"), 2).alias("revenue"))
            .orderBy(F.desc("revenue"))
            .limit(10)
        )
        top_pd = top_spark.toPandas()
        return top_pd, time.perf_counter() - t0
    finally:
        spark.stop()


def main() -> None:
    pd_top, pd_sec = run_pandas()
    spk_top, spk_sec = run_pyspark()

    speedup = (pd_sec / spk_sec) if spk_sec > 0 else 0.0
    summary = pd.DataFrame(
        [
            {"Engine": "Pandas", "Elapsed_s": round(pd_sec, 2), "Relative_Speed": "1.0x (baseline)"},
            {"Engine": "PySpark", "Elapsed_s": round(spk_sec, 2), "Relative_Speed": f"{speedup:.2f}x"},
        ]
    )
    print("\n=== Pandas vs PySpark (Top 10 Customers) ===")
    print(summary.to_string(index=False))
    print("\nPySpark Top 10:")
    print(spk_top.to_string(index=False))


if __name__ == "__main__":
    main()
