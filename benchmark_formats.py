# benchmark_formats.py
"""Benchmark CSV, XLSX, Parquet, ORC, and Feather with hardware and energy metrics."""

from __future__ import annotations

import os
import time
import tracemalloc
from typing import Callable

import numpy as np
import pandas as pd
from faker import Faker

TDP_WATTS: float = 65.0  # Estimated CPU TDP in watts


def generate_benchmark_df(n_rows: int = 500_000, seed: int = 42) -> pd.DataFrame:
    """Create a DataFrame with 500,000 rows for file-format benchmarking."""
    fake = Faker()
    Faker.seed(seed)
    rng = np.random.default_rng(seed)

    return pd.DataFrame(
        {
            "id": np.arange(n_rows, dtype=np.int64),
            "name": [fake.name() for _ in range(n_rows)],
            "email": [fake.email() for _ in range(n_rows)],
            "amount": rng.uniform(10.0, 1000.0, n_rows).round(2),
            "date": pd.date_range("2024-01-01", periods=n_rows, freq="s"),
            "category": rng.choice(["A", "B", "C", "D"], n_rows),
        }
    )


def benchmark_format(
    name: str,
    write_fn: Callable[[str], None],
    read_fn: Callable[[str], pd.DataFrame],
    file_path: str,
) -> dict[str, object]:
    """Measure file size, write/read time, peak memory, CPU time, and energy."""
    tracemalloc.start()
    cpu_start = time.process_time()

    t0 = time.perf_counter()
    write_fn(file_path)
    write_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = read_fn(file_path)
    read_s = time.perf_counter() - t0

    cpu_s = time.process_time() - cpu_start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    size_mb = os.path.getsize(file_path) / (1024**2)
    energy_wh = (cpu_s * TDP_WATTS) / 3600.0

    return {
        "Format": name,
        "Size_MB": round(size_mb, 2),
        "Write_s": round(write_s, 2),
        "Read_s": round(read_s, 2),
        "CPU_s": round(cpu_s, 2),
        "Memory_MB": round(peak_bytes / (1024**2), 2),
        "Energy_Wh": round(energy_wh, 4),
    }


def main() -> None:
    df = generate_benchmark_df(n_rows=500_000)

    specs: list[tuple[str, Callable[[str], None], Callable[[str], pd.DataFrame], str]] = [
        ("CSV", lambda p: df.to_csv(p, index=False), pd.read_csv, "bench_test.csv"),
        ("XLSX", lambda p: df.to_excel(p, index=False, engine="openpyxl"), lambda p: pd.read_excel(p, engine="openpyxl"), "bench_test.xlsx"),
        ("Parquet", lambda p: df.to_parquet(p, index=False), pd.read_parquet, "bench_test.parquet"),
        ("Feather", lambda p: df.to_feather(p), pd.read_feather, "bench_test.feather"),
    ]

    try:
        import pyarrow.orc as _  # noqa: F401
        specs.append(("ORC", lambda p: df.to_orc(p, index=False), pd.read_orc, "bench_test.orc"))
    except Exception as exc:
        print(f"Skipping ORC (not supported in this build): {exc}")

    rows: list[dict[str, object]] = []
    for name, write_fn, read_fn, path in specs:
        try:
            rows.append(benchmark_format(name, write_fn, read_fn, path))
        except Exception as exc:
            print(f"Skipping {name} due to error: {exc}")

    results_df = pd.DataFrame(rows)
    csv_row = results_df.loc[results_df["Format"] == "CSV"]
    if not csv_row.empty:
        csv_energy = float(csv_row["Energy_Wh"].iloc[0])
        if csv_energy > 0:
            pct = ((results_df["Energy_Wh"] - csv_energy) / csv_energy) * 100.0
            results_df["Energy_vs_CSV"] = [
                "Baseline" if fmt == "CSV" else f"{val:+.1f}%"
                for fmt, val in zip(results_df["Format"], pct)
            ]

    print("\n=== Benchmark Results (500,000 rows) ===")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
