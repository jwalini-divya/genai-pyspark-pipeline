from pathlib import Path
import pandas as pd


def test_raw_parquet_files_exist_and_non_empty():
    orders_path = Path("data/raw/orders.parquet")
    products_path = Path("data/raw/products.parquet")
    assert orders_path.exists(), "Missing orders.parquet"
    assert products_path.exists(), "Missing products.parquet"

    orders = pd.read_parquet(orders_path)
    products = pd.read_parquet(products_path)
    assert len(orders) > 0
    assert len(products) > 0
    assert {"customer_id", "product_id", "quantity"}.issubset(orders.columns)
    assert {"product_id", "price"}.issubset(products.columns)


def test_no_negative_quantities_or_prices():
    orders = pd.read_parquet("data/raw/orders.parquet")
    products = pd.read_parquet("data/raw/products.parquet")
    assert (orders["quantity"] > 0).all()
    assert (products["price"] >= 0).all()
