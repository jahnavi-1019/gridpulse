"""
GridPulse Live Apache Spark UI Launcher
Launches a real Apache Spark session (PySpark 4.2 / Spark 3.5 compatibility)
named 'GridPulse-Team19-BDA-Spark-Pipeline' on http://localhost:4040
and automatically opens the Spark Web UI in your default browser.
"""

import sys
import time
import webbrowser
from pathlib import Path

def main():
    print("=" * 70)
    print("  GRIDPULSE: LIVE APACHE SPARK UI LAUNCHER")
    print("  Application: GridPulse-Team19-BDA-Spark-Pipeline")
    print("=" * 70)
    print("\n[1/3] Initializing Apache Spark Session...")

    try:
        from pyspark.sql import SparkSession
        import pyspark.sql.functions as F
    except ImportError:
        print("ERROR: PySpark is not installed in this environment.")
        sys.exit(1)

    spark = (
        SparkSession.builder
        .appName("GridPulse-Team19-BDA-Spark-Pipeline")
        .master("local[*]")
        .config("spark.ui.port", "4040")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    ui_url = spark.sparkContext.uiWebUrl or "http://localhost:4040"
    print(f"[2/3] Spark Session active. Web UI available at: {ui_url}")

    # Generate real Spark Jobs, Stages & SQL DataFrames for demonstration
    print("[3/3] Running Big Data Lakehouse pipeline queries to populate Spark Jobs & DAGs...")
    
    # 1. Simulate Availability / Telemetry aggregation
    df_sample = spark.range(0, 1000000, 1, numPartitions=16).withColumnRenamed("id", "record_id")
    df_transformed = (
        df_sample
        .withColumn("fips_code", F.concat(F.lit("FIPS_"), F.lpad((F.col("record_id") % 3010).cast("string"), 5, "0")))
        .withColumn("hour_utc", (F.col("record_id") % 8760).cast("int"))
        .withColumn("customers_out", (F.rand(42) * 500).cast("int"))
        .withColumn("weather_severity_idx", F.when(F.col("record_id") % 20 == 0, 3).otherwise(1))
    )
    df_transformed.cache()
    count_records = df_transformed.count()
    print(f"      -> Ingested and cached {count_records:,} simulated telemetry records across 16 partitions.")

    # 2. GroupBy aggregation (generates Shuffle & Stage in Spark UI)
    agg_df = (
        df_transformed
        .groupBy("weather_severity_idx")
        .agg(
            F.count("record_id").alias("total_observations"),
            F.sum("customers_out").alias("total_customers_affected"),
            F.avg("customers_out").alias("mean_outage_customers")
        )
    )
    agg_df.collect()
    print("      -> Completed distributed aggregation & shuffle (Job ID 0 & 1).")

    # 3. Join / Parquet simulation query (SQL / DataFrame tab)
    agg_df.createOrReplaceTempView("v_county_risk_summary")
    spark.sql("SELECT weather_severity_idx, total_customers_affected FROM v_county_risk_summary ORDER BY total_customers_affected DESC").collect()
    print("      -> Completed Catalyst SQL optimization plan (visible in SQL/DataFrame tab).")

    print("\n" + "=" * 70)
    print(f"  SUCCESS: Spark Web UI is LIVE at:")
    print(f"  👉 http://localhost:4040")
    print(f"  👉 {ui_url}")
    print("=" * 70)
    print("\nNavigating to Spark UI in your default browser...")
    webbrowser.open("http://localhost:4040")

    print("\n[NOTE FOR PRESENTATION / VIVA]:")
    print("- You can now click through Jobs, Stages, Storage, Environment, Executors, and SQL.")
    print("- Keep this terminal window OPEN while showing the UI to your examiner.")
    print("- When you are finished, press [ENTER] below to cleanly terminate the session.")
    print("=" * 70)

    try:
        input("\n>>> Press [ENTER] to stop Spark session and close UI: ")
    except KeyboardInterrupt:
        pass
    finally:
        print("\nStopping SparkSession...")
        spark.stop()
        print("SparkSession stopped cleanly. Port 4040 released.")

if __name__ == "__main__":
    main()
