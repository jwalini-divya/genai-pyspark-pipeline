# GenAI PySpark Pipeline (ShopMax E-Commerce)
End-to-end local data engineering and analytics project using Python, Pandas, and PySpark.
- `src/spark_analytics.py` -> SalesAnalytics (AQE, Kryo, MoM window trends)
- `run_analytics.py` -> Pipeline runner
- `compare_pandas_pyspark.py` -> Local Pandas vs PySpark benchmark (1.52s vs 15.23s on 1M rows)
- `scheduler.py` -> 6-hour recurring runner
