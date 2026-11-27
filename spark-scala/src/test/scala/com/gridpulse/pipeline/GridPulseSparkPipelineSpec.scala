package com.gridpulse.pipeline

import org.scalatest.funsuite.AnyFunSuite
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import java.sql.Timestamp

class GridPulseSparkPipelineSpec extends AnyFunSuite {

  lazy val spark: SparkSession = GridPulseSparkPipeline.createSparkSession("GridPulse-Spark-Test")

  test("Completeness tiers and empirical weights match Missing_Data_Sensitivity_Summary.csv") {
    import spark.implicits._
    val sampleDf = Seq(
      ("01001", 100.0),
      ("01001", 85.0),
      ("01001", 60.0),
      ("01001", 25.0),
      ("01001", 0.0)
    ).toDF("fips_code", "source_completeness_pct")

    val enriched = GridPulseSparkPipeline.enrichWithCompletenessTier(sampleDf, "source_completeness_pct")
    val rows = enriched.select("completeness_tier", "completeness_reliability_weight").collect()

    assert(rows(0).getString(0) == "100% Complete" && rows(0).getDouble(1) == 1.0000)
    assert(rows(1).getString(0) == "75% - 99% Complete" && rows(1).getDouble(1) == 0.8125)
    assert(rows(2).getString(0) == "50% - 74% Complete" && rows(2).getDouble(1) == 0.5625)
    assert(rows(3).getString(0) == "< 50% Complete" && rows(3).getDouble(1) == 0.2500)
    assert(rows(4).getString(0) == "Missing / Unverified" && rows(4).getDouble(1) == 0.0000)
  }

  test("Target construction prevents ongoing-event leakage and labels new events in 24h and 48h horizons") {
    import spark.implicits._
    val panel = Seq(
      ("01001", Timestamp.valueOf("2022-05-01 00:00:00"), 1),
      ("01001", Timestamp.valueOf("2022-05-01 12:00:00"), 1),
      ("01001", Timestamp.valueOf("2022-05-05 00:00:00"), 0) // Unverified future window
    ).toDF("fips_code", "hour_utc", "future_window_verified")

    val events = Seq(
      // Ongoing event started at 00:00:00 (must NOT trigger outage_next_24h at 00:00:00)
      ("01001", 101L, Timestamp.valueOf("2022-05-01 00:00:00"), 50.0, 5L),
      // New event starting at +30 hours from 2022-05-01 00:00:00 (in 48h window for 00:00, in 24h window for 12:00)
      ("01001", 102L, Timestamp.valueOf("2022-05-02 06:00:00"), 250.0, 10L)
    ).toDF("fips_code", "new_event_no", "event_start_utc", "event_max_outage", "event_duration_hr")

    val result = GridPulseSparkPipeline.constructForecastingTargets(panel, events)
      .orderBy("hour_utc")
      .collect()

    // At 2022-05-01 00:00:00: event 101 started at t (not > t), event 102 starts at +30h -> 24h=0, 48h=1
    assert(result(0).getAs[Int]("outage_next_24h") == 0)
    assert(result(0).getAs[Int]("outage_next_48h") == 1)
    assert(result(0).getAs[Double]("future_max_outage_48h") == 250.0)

    // At 2022-05-01 12:00:00: event 102 starts at +18h -> 24h=1, 48h=1
    assert(result(1).getAs[Int]("outage_next_24h") == 1)
    assert(result(1).getAs[Int]("outage_next_48h") == 1)
    assert(result(1).getAs[Double]("future_max_outage_24h") == 250.0)
    assert(result(1).getAs[Double]("future_duration_24h") == 10.0)

    // At 2022-05-05 00:00:00: unverified future window with no event -> NULL
    assert(result(2).isNullAt(result(2).fieldIndex("outage_next_24h")))
  }
}
