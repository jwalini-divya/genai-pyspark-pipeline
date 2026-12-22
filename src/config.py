# src/config.py
from pathlib import Path


class Config:
    """Project configuration settings."""

    # Paths
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    RAW_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DIR: Path = DATA_DIR / "processed"

    # Data generation defaults
    NUM_CUSTOMERS: int = 100_000
    NUM_PRODUCTS: int = 10_000
    NUM_ORDERS: int = 1_000_000
    RANDOM_SEED: int = 42

    # Spark settings
    SPARK_MEMORY: str = "4g"
    SPARK_CORES: int = 4


config = Config()
