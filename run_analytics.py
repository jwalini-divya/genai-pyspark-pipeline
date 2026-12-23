# run_analytics.py
"""Execute PySpark SalesAnalytics pipeline on Parquet datasets in data/raw/."""

from __future__ import annotations

import time
from pathlib import Path

from src.config import config
from src.spark_analytics import SalesAnalytics


def main() -> None:
    analytics = SalesAnalytics()
    spark = analytics.spark
    pipeline_start = time.perf_counter()

    try:
        raw_dir = Path(config.RAW_DIR)
        customers_path = raw_dir / "customers.parquet"
        products_path = raw_dir / "products.parquet"
        orders_path = raw_dir / "orders.parquet"

        # Fallback: if only CSVs exist in data/raw/, convert them to Parquet once
        if not (products_path.exists() and orders_path.exists()):
            customers_csv = raw_dir / "customers.csv"
            products_csv = raw_dir / "products.csv"
            orders_csv = raw_dir / "orders.csv"
            if products_csv.exists() and orders_csv.exists():
                print("Parquet files not found in data/raw/. Converting CSVs to Parquet...")
                if customers_csv.exists():
                    spark.read.option("header", True).option("inferSchema", True).csv(str(customers_csv)).write.mode("overwrite").parquet(str(customers_path))
                spark.read.option("header", True).option("inferSchema", True).csv(str(products_csv)).write.mode("overwrite").parquet(str(products_path))
                spark.read.option("header", True).option("inferSchema", True).csv(str(orders_csv)).write.mode("overwrite").parquet(str(orders_path))
            else:
                raise FileNotFoundError(
                    f"Missing Parquet/CSV files in {raw_dir}. Run `py -m src.data_generator` first."
                )

        customers_df = analytics.load_parquet(customers_path)
        products_df = analytics.load_parquet(products_path)
        orders_df = analytics.load_parquet(orders_path)
        print(f"Loaded customers={customers_df.count():,}, products={products_df.count():,}, orders={orders_df.count():,}")

        t0 = time.perf_counter()
        top_customers = analytics.top_customers_by_revenue(orders_df, products_df, n=10)
        print("\n=== Top 10 Customers by Revenue ===")
        top_customers.show(truncate=False)
        print(f"top_customers_by_revenue took {time.perf_counter() - t0:.2f}s")

        t0 = time.perf_counter()
        category_sales = analytics.sales_by_category(orders_df, products_df)
        print("\n=== Sales by Category ===")
        category_sales.show(truncate=False)
        print(f"sales_by_category took {time.perf_counter() - t0:.2f}s")

        t0 = time.perf_counter()
        trends = analytics.monthly_trends(orders_df, products_df)
        print("\n=== Monthly Revenue & MoM Growth ===")
        trends.show(50, truncate=False)
        print(f"monthly_trends took {time.perf_counter() - t0:.2f}s")

        print(f"\nCompleted in {time.perf_counter() - pipeline_start:.2f}s")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
