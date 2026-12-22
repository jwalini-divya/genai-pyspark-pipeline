# src/data_generator.py
"""Synthetic e-commerce data generator using Faker, NumPy, pandas, and tqdm."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm

from src.config import config

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class SyntheticDataGenerator:
    """Generate synthetic e-commerce customers, products, and orders."""

    CATEGORIES: tuple[str, ...] = (
        "Electronics",
        "Clothing",
        "Home",
        "Sports",
        "Books",
    )

    def __init__(
        self,
        seed: int = config.RANDOM_SEED,
        locale: str = "en_US",
        batch_size: int = 25_000,
    ) -> None:
        """Initialize Faker, NumPy RNG, and logging state."""
        self.seed = seed
        self.batch_size = batch_size
        self.faker = Faker(locale)
        Faker.seed(seed)
        self.rng = np.random.default_rng(seed)
        logger.info("Initialized SyntheticDataGenerator (seed=%s, batch_size=%s)", seed, batch_size)

    def generate_customers(
        self,
        num_customers: int = config.NUM_CUSTOMERS,
        start_date: datetime = datetime(2020, 1, 1),
        end_date: datetime = datetime(2026, 12, 31),
    ) -> pd.DataFrame:
        """Generate customer records with normal-distributed ages around 35."""
        logger.info("Generating %s customers...", f"{num_customers:,}")

        ages = np.clip(np.rint(self.rng.normal(loc=35.0, scale=10.0, size=num_customers)), 18, 80).astype(int)
        span_days = max((end_date - start_date).days, 1)
        reg_offsets = self.rng.integers(0, span_days, size=num_customers)

        customer_ids: list[int] = []
        names: list[str] = []
        emails: list[str] = []
        cities: list[str] = []
        countries: list[str] = []
        reg_dates: list[str] = []

        for start_idx in tqdm(range(0, num_customers, self.batch_size), desc="Customers", unit="batch"):
            end_idx = min(start_idx + self.batch_size, num_customers)
            for idx in range(start_idx, end_idx):
                customer_ids.append(idx + 1)
                name = self.faker.name()
                names.append(name)
                slug = name.lower().replace(" ", ".").replace("'", "")
                emails.append(f"{slug}.{idx + 1}@{self.faker.free_email_domain()}")
                cities.append(self.faker.city())
                countries.append(self.faker.country())
                reg_dt = start_date + timedelta(days=int(reg_offsets[idx]))
                reg_dates.append(reg_dt.strftime("%Y-%m-%d"))

        df = pd.DataFrame(
            {
                "customer_id": customer_ids,
                "name": names,
                "email": emails,
                "age": ages,
                "city": cities,
                "country": countries,
                "registration_date": pd.to_datetime(reg_dates),
            }
        )
        logger.info("Generated customers DataFrame with shape %s", df.shape)
        return df

    def generate_products(self, num_products: int = config.NUM_PRODUCTS) -> pd.DataFrame:
        """Generate product catalog records across standard e-commerce categories."""
        logger.info("Generating %s products...", f"{num_products:,}")

        categories = self.rng.choice(self.CATEGORIES, size=num_products)
        prices = np.round(self.rng.uniform(10.0, 500.0, size=num_products), 2)
        stock = self.rng.integers(0, 1000, size=num_products)
        ratings = np.round(np.clip(self.rng.normal(loc=4.1, scale=0.6, size=num_products), 1.0, 5.0), 1)

        product_ids = np.arange(1, num_products + 1, dtype=int)
        names: list[str] = []

        for start_idx in tqdm(range(0, num_products, self.batch_size), desc="Products", unit="batch"):
            end_idx = min(start_idx + self.batch_size, num_products)
            for idx in range(start_idx, end_idx):
                cat = categories[idx]
                names.append(f"{cat} {self.faker.word().title()} {idx + 1}")

        df = pd.DataFrame(
            {
                "product_id": product_ids,
                "name": names,
                "category": categories,
                "price": prices,
                "stock": stock,
                "rating": ratings,
            }
        )
        logger.info("Generated products DataFrame with shape %s", df.shape)
        return df

    def _pareto_customer_weights(self, num_customers: int, alpha: float = 1.16) -> np.ndarray:
        """Compute Pareto weights so roughly 20% of customers drive ~80% of orders."""
        raw = self.rng.pareto(a=alpha, size=num_customers) + 1.0
        weights = raw / raw.sum()
        return weights

    def generate_orders(
        self,
        num_orders: int = config.NUM_ORDERS,
        num_customers: int = config.NUM_CUSTOMERS,
        num_products: int = config.NUM_PRODUCTS,
        start_date: datetime = datetime(2023, 1, 1),
        end_date: datetime = datetime(2026, 12, 31),
    ) -> pd.DataFrame:
        """Generate orders using a Pareto customer distribution and quantities 1-10."""
        logger.info(
            "Generating %s orders across %s customers and %s products...",
            f"{num_orders:,}",
            f"{num_customers:,}",
            f"{num_products:,}",
        )

        customer_weights = self._pareto_customer_weights(num_customers)
        span_days = max((end_date - start_date).days, 1)
        base_ts = np.datetime64(start_date.strftime("%Y-%m-%d"), "D")

        order_chunks: list[pd.DataFrame] = []
        order_start_id = 1

        for start_idx in tqdm(range(0, num_orders, self.batch_size), desc="Orders", unit="batch"):
            size = min(self.batch_size, num_orders - start_idx)
            order_ids = np.arange(order_start_id, order_start_id + size, dtype=np.int64)
            order_start_id += size

            customer_ids = self.rng.choice(num_customers, size=size, replace=True, p=customer_weights) + 1
            product_ids = self.rng.integers(1, num_products + 1, size=size, dtype=np.int64)
            quantities = self.rng.integers(1, 11, size=size, dtype=np.int8)
            day_offsets = self.rng.integers(0, span_days, size=size, dtype=np.int32)
            order_dates = base_ts + day_offsets.astype("timedelta64[D]")

            order_chunks.append(
                pd.DataFrame(
                    {
                        "order_id": order_ids,
                        "customer_id": customer_ids.astype(np.int64),
                        "product_id": product_ids,
                        "quantity": quantities,
                        "order_date": pd.to_datetime(order_dates),
                    }
                )
            )

        orders_df = pd.concat(order_chunks, ignore_index=True)
        logger.info("Generated orders DataFrame with shape %s", orders_df.shape)
        return orders_df

    def save_to_csv(
        self,
        customers_df: pd.DataFrame,
        products_df: pd.DataFrame,
        orders_df: pd.DataFrame,
        output_dir: Optional[Path] = None,
    ) -> None:
        """Save generated DataFrames to CSV files in the target directory."""
        target_dir = Path(output_dir) if output_dir else config.RAW_DIR
        target_dir.mkdir(parents=True, exist_ok=True)

        customers_df.to_csv(target_dir / "customers.csv", index=False)
        products_df.to_csv(target_dir / "products.csv", index=False)
        orders_df.to_csv(target_dir / "orders.csv", index=False)
        logger.info("Saved CSV datasets to %s", target_dir)


if __name__ == "__main__":
    generator = SyntheticDataGenerator()
    customers = generator.generate_customers()
    products = generator.generate_products()
    orders = generator.generate_orders()
    generator.save_to_csv(customers, products, orders)
