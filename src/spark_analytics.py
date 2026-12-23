# src/spark_analytics.py
"""PySpark analytics module for e-commerce sales insights."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.config import config

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class SalesAnalytics:
    """Run distributed sales aggregations and growth trends using PySpark."""

    def __init__(self, spark: SparkSession | None = None) -> None:
        """Initialize SalesAnalytics with an existing or newly created SparkSession."""
        self.spark: SparkSession = spark or self.create_spark_session()

    def create_spark_session(
        self,
        app_name: str = "GenAISalesAnalytics",
        memory: str = config.SPARK_MEMORY,
        cores: int = config.SPARK_CORES,
    ) -> SparkSession:
        """Configure a local SparkSession with 4GB memory, AQE, and Kryo serialization."""
        logger.info("Creating local SparkSession (memory=%s, cores=%s)...", memory, cores)
        spark = (
            SparkSession.builder.appName(app_name)
            .master(f"local[{cores}]")
            .config("spark.driver.memory", memory)
            .config("spark.executor.memory", memory)
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
            .config("spark.sql.shuffle.partitions", str(cores * 2))
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("WARN")
        return spark

    def load_parquet(self, path: Union[str, Path]) -> DataFrame:
        """Load a Parquet file or directory into a Spark DataFrame."""
        resolved = str(Path(path))
        logger.info("Loading Parquet data from %s", resolved)
        return self.spark.read.parquet(resolved)

    def top_customers_by_revenue(
        self,
        orders_df: DataFrame,
        products_df: DataFrame,
        n: int = 10,
    ) -> DataFrame:
        """Join orders with products, compute total spend per customer, and return top N."""
        joined = orders_df.join(F.broadcast(products_df), on="product_id", how="inner")
        return (
            joined.withColumn("line_revenue", F.col("quantity") * F.col("price"))
            .groupBy("customer_id")
            .agg(
                F.round(F.sum("line_revenue"), 2).alias("total_revenue"),
                F.sum("quantity").alias("total_units"),
                F.count("order_id").alias("order_count"),
            )
            .orderBy(F.desc("total_revenue"))
            .limit(n)
        )

    def sales_by_category(
        self,
        orders_df: DataFrame,
        products_df: DataFrame,
    ) -> DataFrame:
        """Group by product category and compute total revenue and units sold."""
        joined = orders_df.join(F.broadcast(products_df), on="product_id", how="inner")
        return (
            joined.withColumn("line_revenue", F.col("quantity") * F.col("price"))
            .groupBy("category")
            .agg(
                F.sum("quantity").alias("units_sold"),
                F.round(F.sum("line_revenue"), 2).alias("revenue"),
            )
            .orderBy(F.desc("revenue"))
        )

    def monthly_trends(
        self,
        orders_df: DataFrame,
        products_df: DataFrame,
    ) -> DataFrame:
        """Calculate monthly revenue and month-over-month (MoM) growth percentage."""
        joined = orders_df.join(F.broadcast(products_df), on="product_id", how="inner")
        monthly = (
            joined.withColumn("year_month", F.date_format(F.to_date("order_date"), "yyyy-MM"))
            .withColumn("line_revenue", F.col("quantity") * F.col("price"))
            .groupBy("year_month")
            .agg(
                F.round(F.sum("line_revenue"), 2).alias("monthly_revenue"),
                F.sum("quantity").alias("units_sold"),
            )
        )

        window_spec = Window.orderBy("year_month")
        return (
            monthly.withColumn("prev_month_revenue", F.lag("monthly_revenue").over(window_spec))
            .withColumn(
                "mom_growth_pct",
                F.when(
                    F.col("prev_month_revenue").isNotNull() & (F.col("prev_month_revenue") != 0),
                    F.round(
                        ((F.col("monthly_revenue") - F.col("prev_month_revenue")) / F.col("prev_month_revenue"))
                        * 100.0,
                        2,
                    ),
                ),
            )
            .orderBy("year_month")
        )
