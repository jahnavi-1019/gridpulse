package com.gridpulse.pipeline

import org.apache.spark.sql.{DataFrame, Dataset, SaveMode, SparkSession}
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

/**
 * Strongly-typed Dataset domain models for the GridPulse Spark + Scala pipeline.
 */
case class RawOutageRecord(
    fips_code: String,
    hour_utc: java.sql.Timestamp,
    max_rolling_avg: Double,
    state: String,
    county: String,
    median_sum: Double,
    new_event_no: Long,
    evDur_Hr: Long,
    evDur_day: Long,
    Max_outage: Double,
    source_completeness_pct: Double,
    event_mean_completeness_pct: Double,
    event_min_completeness_pct: Double,
    WFO: String,
    Matched_Events: String,
    Matched_Count: Long
)

case class DailyAvailabilityRecord(
    fips_code: String,
    date_utc: java.sql.Date,
    expected_15min_records: Int,
    observed_15min_records: Int,
    missing_15min_records: Int,
    source_record_availability_pct: Double
)

/**
 * Phase 2: Distributed Data Preprocessing, Source Availability Verification,
 * Causal NWS VTEC Warning Integration, and Target Variable Construction using
 * Apache Spark and Scala (Spark SQL, DataFrame, and Dataset APIs).
 */
object GridPulseSparkPipeline {

  // US State Postal Abbreviation to 2-digit FIPS Prefix mapping for NWS_UGC decoding
  val StateAbbrToFips: Map[String, String] = Map(
    "AL" -> "01", "AK" -> "02", "AZ" -> "04", "AR" -> "05", "CA" -> "06",
    "CO" -> "08", "CT" -> "09", "DE" -> "10", "DC" -> "11", "FL" -> "12",
    "GA" -> "13", "HI" -> "15", "ID" -> "16", "IL" -> "17", "IN" -> "18",
    "IA" -> "19", "KS" -> "20", "KY" -> "21", "LA" -> "22", "ME" -> "23",
    "MD" -> "24", "MA" -> "25", "MI" -> "26", "MN" -> "27", "MS" -> "28",
    "MO" -> "29", "MT" -> "30", "NE" -> "31", "NV" -> "32", "NH" -> "33",
    "NJ" -> "34", "NM" -> "35", "NY" -> "36", "NC" -> "37", "ND" -> "38",
    "OH" -> "39", "OK" -> "40", "OR" -> "41", "PA" -> "42", "RI" -> "44",
    "SC" -> "45", "SD" -> "46", "TN" -> "47", "TX" -> "48", "UT" -> "49",
    "VT" -> "50", "VA" -> "51", "WA" -> "53", "WV" -> "54", "WI" -> "55",
    "WY" -> "56"
  )

  // Major US Federal Fixed/Floating Holiday month-day approximations for grid load modeling
  val FixedHolidayMonthDays: Seq[String] = Seq(
    "01-01", "01-15", "02-19", "05-27", "06-19", "07-04", "09-02", "11-11", "11-28", "12-25"
  )

  def createSparkSession(appName: String = "GridPulse-Spark-Scala-Pipeline"): SparkSession = {
    val spark = SparkSession
      .builder()
      .appName(appName)
      .master(sys.env.getOrElse("SPARK_MASTER", "local[*]"))
      .config("spark.sql.session.timeZone", "UTC")
      .config("spark.sql.LegacyTimeParserPolicy", "CORRECTED")
      .config("spark.sql.parquet.compression.codec", "snappy")
      .config("spark.sql.shuffle.partitions", "64")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark
  }

  /**
   * 1. Load and validate Eagle_I_US_2024_with_VTEC_Updated.csv using Dataset API.
   * Normalizes fips_code to 5-character zero-padded strings and parses Hour in UTC.
   */
  def loadAndCleanOutages(spark: SparkSession, path: String): Dataset[RawOutageRecord] = {
    import spark.implicits._

    val rawDf = spark.read
      .option("header", "true")
      .option("inferSchema", "false")
      .csv(path)

    val cleanedDf = rawDf
      .withColumn("fips_code", lpad(trim(col("fips_code")), 5, "0"))
      .filter(col("fips_code").rlike("^[0-9]{5}$"))
      .withColumn("hour_utc", to_timestamp(col("Hour"), "yyyy-MM-dd'T'HH:mm:ss'Z'"))
      .filter(col("hour_utc").isNotNull)
      .withColumn("max_rolling_avg", greatest(col("max_rolling_avg").cast(DoubleType), lit(0.0)))
      .withColumn("median_sum", greatest(col("median_sum").cast(DoubleType), lit(0.0)))
      .withColumn("new_event_no", col("new_event_no").cast(LongType))
      .withColumn("evDur_Hr", greatest(col("evDur_Hr").cast(LongType), lit(1L)))
      .withColumn("evDur_day", greatest(col("evDur_day").cast(LongType), lit(0L)))
      .withColumn("Max_outage", greatest(col("Max_outage").cast(DoubleType), lit(0.0)))
      .withColumn("source_completeness_pct", col("source_completeness_pct").cast(DoubleType))
      .withColumn("event_mean_completeness_pct", col("event_mean_completeness_pct").cast(DoubleType))
      .withColumn("event_min_completeness_pct", col("event_min_completeness_pct").cast(DoubleType))
      .withColumn("WFO", upper(trim(col("WFO"))))
      .withColumn("Matched_Events", coalesce(trim(col("Matched_Events")), lit("NONE")))
      .withColumn("Matched_Count", coalesce(col("Matched_Count").cast(LongType), lit(0L)))
      .drop("Hour")
      .dropDuplicates("fips_code", "hour_utc")

    cleanedDf.as[RawOutageRecord]
  }

  /**
   * 2. Load and validate EAGLEI_Source_Record_Availability.csv.
   */
  def loadDailyAvailability(spark: SparkSession, path: String): Dataset[DailyAvailabilityRecord] = {
    import spark.implicits._

    spark.read
      .option("header", "true")
      .csv(path)
      .withColumn("fips_code", lpad(trim(col("fips_code")), 5, "0"))
      .withColumn("date_utc", to_date(col("Date"), "M/d/yyyy"))
      .filter(col("fips_code").rlike("^[0-9]{5}$") && col("date_utc").isNotNull)
      .withColumn("expected_15min_records", col("expected_15min_records").cast(IntegerType))
      .withColumn("observed_15min_records", col("observed_15min_records").cast(IntegerType))
      .withColumn("missing_15min_records", col("missing_15min_records").cast(IntegerType))
      .withColumn("source_record_availability_pct", col("source_record_availability_pct").cast(DoubleType))
      .drop("Date")
      .dropDuplicates("fips_code", "date_utc")
      .as[DailyAvailabilityRecord]
  }

  /**
   * 3. Load and clean NWS_WARNINGS_COMBINED_data_Updated.csv with dual-format UTC timestamp parsing
   * and decode direct County UGC codes (<StateAbbr>C<3-digit-county>) into 5-digit county FIPS.
   */
  def loadAndCleanNwsWarnings(spark: SparkSession, path: String): DataFrame = {
    val stateMapExpr = typedLit(StateAbbrToFips)

    val rawNws = spark.read
      .option("header", "true")
      .option("mode", "PERMISSIVE")
      .csv(path)

    rawNws
      .withColumn("WFO", upper(trim(col("WFO"))))
      .withColumn("PHENOM", upper(trim(col("PHENOM"))))
      .withColumn("GTYPE", upper(trim(col("GTYPE"))))
      .withColumn("SIG", upper(trim(col("SIG"))))
      .withColumn(
        "issued_utc",
        coalesce(
          to_timestamp(col("ISSUED"), "yyyy-MM-dd HH:mm"),
          to_timestamp(col("ISSUED"), "M/d/yyyy H:mm"),
          to_timestamp(col("ISSUED"), "yyyy-MM-dd HH:mm:ss")
        )
      )
      .withColumn(
        "raw_expired_utc",
        coalesce(
          to_timestamp(col("EXPIRED"), "yyyy-MM-dd HH:mm"),
          to_timestamp(col("EXPIRED"), "M/d/yyyy H:mm"),
          to_timestamp(col("EXPIRED"), "yyyy-MM-dd HH:mm:ss")
        )
      )
      .withColumn(
        "init_exp_utc",
        coalesce(
          to_timestamp(col("INIT_EXP"), "yyyy-MM-dd HH:mm"),
          to_timestamp(col("INIT_EXP"), "M/d/yyyy H:mm")
        )
      )
      .filter(col("issued_utc").isNotNull && col("WFO").isNotNull && col("PHENOM").isNotNull)
      // Guard against corrupted EXPIRED timestamps prior to ISSUED (e.g. 2006 placeholder)
      .withColumn(
        "expired_utc",
        when(col("raw_expired_utc").isNotNull && col("raw_expired_utc") >= col("issued_utc"), col("raw_expired_utc"))
          .when(col("init_exp_utc").isNotNull && col("init_exp_utc") >= col("issued_utc"), col("init_exp_utc"))
          .otherwise(expr("issued_utc + INTERVAL 1 HOUR"))
      )
      .withColumn(
        "warning_duration_hr",
        greatest((unix_timestamp(col("expired_utc")) - unix_timestamp(col("issued_utc"))) / 3600.0, lit(0.25))
      )
      .withColumn("nws_ugc_clean", when(col("NWS_UGC") === "None" || trim(col("NWS_UGC")) === "", lit(null: String)).otherwise(upper(trim(col("NWS_UGC")))))
      .withColumn("ugc_state_abbr", when(length(col("nws_ugc_clean")) === 6, substring(col("nws_ugc_clean"), 1, 2)))
      .withColumn("ugc_type", when(length(col("nws_ugc_clean")) === 6, substring(col("nws_ugc_clean"), 3, 1)))
      .withColumn("ugc_num", when(length(col("nws_ugc_clean")) === 6, substring(col("nws_ugc_clean"), 4, 3)))
      .withColumn(
        "direct_fips_code",
        when(col("ugc_type") === "C" && stateMapExpr(col("ugc_state_abbr")).isNotNull,
          concat(stateMapExpr(col("ugc_state_abbr")), col("ugc_num"))
        ).otherwise(lit(null: String))
      )
      .withColumn("is_emergency_flag", when(lower(col("IS_EMERGENCY")) === "true", lit(1)).otherwise(lit(0)))
      .withColumn("hvtec_sev_clean", when(col("HVTEC_SEVERITY").isin("None", "", "N", "0", "U"), lit(0))
        .when(col("HVTEC_SEVERITY") === "1", lit(1))
        .when(col("HVTEC_SEVERITY") === "2", lit(2))
        .when(col("HVTEC_SEVERITY") === "3", lit(3))
        .otherwise(lit(0)))
      .withColumn("wind_mph", when(col("WINDTAG").rlike("^[0-9.]+$"), col("WINDTAG").cast(DoubleType)).otherwise(lit(0.0)))
      .withColumn("hail_in", when(col("HAILTAG").rlike("^[0-9.]+$"), col("HAILTAG").cast(DoubleType)).otherwise(lit(0.0)))
      .withColumn("has_tornado_tag", when(col("TORNADOTAG").isNotNull && !col("TORNADOTAG").isin("None", ""), lit(1)).otherwise(lit(0)))
  }

  /**
   * 4. Extract Event-Level Ground Truth Boundaries per (fips_code, new_event_no).
   * Prevents ongoing-event duration/peak leakage into historical features while enabling
   * exact target construction for newly initiated events in (t, t+24h] and (t, t+48h].
   */
  def extractCountyEventBoundaries(outagesDs: Dataset[RawOutageRecord]): DataFrame = {
    outagesDs.toDF()
      .groupBy("fips_code", "new_event_no")
      .agg(
        min("hour_utc").as("event_start_utc"),
        max("hour_utc").as("event_last_matched_utc"),
        first("evDur_Hr").as("event_duration_hr"),
        first("Max_outage").as("event_max_outage"),
        max("max_rolling_avg").as("event_max_observed_rolling_avg"),
        first("event_mean_completeness_pct").as("event_mean_completeness_pct"),
        first("event_min_completeness_pct").as("event_min_completeness_pct"),
        first("WFO").as("WFO"),
        first("state").as("state"),
        first("county").as("county")
      )
      .withColumn(
        "event_end_utc",
        expr("event_start_utc + make_interval(0, 0, 0, 0, CAST(event_duration_hr - 1 AS INT), 0, 0)")
      )
  }

  /**
   * 5. Assign Completeness Tiers and Empirical Reliability Weights
   * directly from Missing_Data_Sensitivity_Summary.csv:
   * - 100% Complete: Median Relative Diff = 0.0% -> weight = 1.0000
   * - 75% - 99% Complete: Median Relative Diff = 18.75% -> weight = 0.8125
   * - 50% - 74% Complete: Median Relative Diff = 43.75% -> weight = 0.5625
   * - < 50% Complete: Median Relative Diff = 75.0% -> weight = 0.2500
   */
  def enrichWithCompletenessTier(df: DataFrame, completenessColName: String): DataFrame = {
    df.withColumn(
        "completeness_tier",
        when(col(completenessColName) >= 100.0, lit("100% Complete"))
          .when(col(completenessColName) >= 75.0, lit("75% - 99% Complete"))
          .when(col(completenessColName) >= 50.0, lit("50% - 74% Complete"))
          .when(col(completenessColName) > 0.0, lit("< 50% Complete"))
          .otherwise(lit("Missing / Unverified"))
      )
      .withColumn(
        "completeness_reliability_weight",
        when(col(completenessColName) >= 100.0, lit(1.0000))
          .when(col(completenessColName) >= 75.0, lit(0.8125))
          .when(col(completenessColName) >= 50.0, lit(0.5625))
          .when(col(completenessColName) > 0.0, lit(0.2500))
          .otherwise(lit(0.0000))
      )
  }

  /**
   * 6. Construct Forecasting Targets (24h and 48h Classification & Regression)
   * without any future leakage into features, distinguishing ongoing outages from
   * newly initiated events starting in (t, t+24h] and (t, t+48h].
   */
  def constructForecastingTargets(
      panelDf: DataFrame,
      eventsDf: DataFrame
  ): DataFrame = {
    val p = panelDf.alias("p")
    val e = eventsDf.select(
      col("fips_code").as("ev_fips"),
      col("new_event_no").as("future_event_no"),
      col("event_start_utc"),
      col("event_max_outage"),
      col("event_duration_hr")
    ).alias("e")

    // Join future newly initiated events where event_start_utc is strictly in (t, t + 48 hours]
    val joinedFuture = p.join(
      e,
      col("p.fips_code") === col("e.ev_fips") &&
        col("e.event_start_utc") > col("p.hour_utc") &&
        col("e.event_start_utc") <= expr("p.hour_utc + INTERVAL 48 HOURS"),
      "left"
    )

    val horizonAgg = joinedFuture
      .withColumn(
        "is_new_24h",
        when(
          col("e.event_start_utc").isNotNull &&
            col("e.event_start_utc") <= expr("p.hour_utc + INTERVAL 24 HOURS"),
          lit(1)
        ).otherwise(lit(0))
      )
      .withColumn(
        "is_new_48h",
        when(col("e.event_start_utc").isNotNull, lit(1)).otherwise(lit(0))
      )
      .withColumn(
        "mag_24h_candidate",
        when(col("is_new_24h") === 1, col("e.event_max_outage")).otherwise(lit(0.0))
      )
      .withColumn(
        "mag_48h_candidate",
        when(col("is_new_48h") === 1, col("e.event_max_outage")).otherwise(lit(0.0))
      )
      .withColumn(
        "dur_24h_candidate",
        when(col("is_new_24h") === 1, col("e.event_duration_hr").cast(DoubleType)).otherwise(lit(0.0))
      )
      .withColumn(
        "dur_48h_candidate",
        when(col("is_new_48h") === 1, col("e.event_duration_hr").cast(DoubleType)).otherwise(lit(0.0))
      )
      .groupBy("p.fips_code", "p.hour_utc")
      .agg(
        max("is_new_24h").as("raw_outage_next_24h"),
        max("is_new_48h").as("raw_outage_next_48h"),
        max("mag_24h_candidate").as("raw_future_max_outage_24h"),
        max("mag_48h_candidate").as("raw_future_max_outage_48h"),
        max("dur_24h_candidate").as("raw_future_duration_24h"),
        max("dur_48h_candidate").as("raw_future_duration_48h")
      )

    panelDf
      .join(horizonAgg, Seq("fips_code", "hour_utc"), "left")
      .withColumn(
        "outage_next_24h",
        when(col("raw_outage_next_24h") === 1, lit(1))
          .when(col("future_window_verified") === 1, lit(0))
          .otherwise(lit(null: Integer))
      )
      .withColumn(
        "outage_next_48h",
        when(col("raw_outage_next_48h") === 1, lit(1))
          .when(col("future_window_verified") === 1, lit(0))
          .otherwise(lit(null: Integer))
      )
      .withColumn(
        "future_max_outage_24h",
        when(col("outage_next_24h").isNotNull, coalesce(col("raw_future_max_outage_24h"), lit(0.0)))
          .otherwise(lit(null: Double))
      )
      .withColumn(
        "future_max_outage_48h",
        when(col("outage_next_48h").isNotNull, coalesce(col("raw_future_max_outage_48h"), lit(0.0)))
          .otherwise(lit(null: Double))
      )
      .withColumn(
        "future_duration_24h",
        when(col("outage_next_24h").isNotNull, coalesce(col("raw_future_duration_24h"), lit(0.0)))
          .otherwise(lit(null: Double))
      )
      .withColumn(
        "future_duration_48h",
        when(col("outage_next_48h").isNotNull, coalesce(col("raw_future_duration_48h"), lit(0.0)))
          .otherwise(lit(null: Double))
      )
      .drop(
        "raw_outage_next_24h",
        "raw_outage_next_48h",
        "raw_future_max_outage_24h",
        "raw_future_max_outage_48h",
        "raw_future_duration_24h",
        "raw_future_duration_48h"
      )
  }

  /**
   * 7. Add Temporal Calendar Features and Historical Causal Lag Features.
   */
  def addTemporalAndCausalLagFeatures(df: DataFrame): DataFrame = {
    val wCountyTime = Window.partitionBy("fips_code").orderBy(col("hour_utc").cast("long"))
    val w7d = wCountyTime.rangeBetween(-7 * 86400L, -3600L)
    val w30d = wCountyTime.rangeBetween(-30 * 86400L, -3600L)
    val w1h = wCountyTime.rangeBetween(-3600L, -3600L)
    val w3h = wCountyTime.rangeBetween(-3 * 3600L, -3600L)
    val w6h = wCountyTime.rangeBetween(-6 * 3600L, -3600L)
    val w12h = wCountyTime.rangeBetween(-12 * 3600L, -3600L)
    val w24h = wCountyTime.rangeBetween(-24 * 3600L, -3600L)
    val wPastAll = wCountyTime.rangeBetween(Window.unboundedPreceding, -3600L)

    df.withColumn("hour_of_day", hour(col("hour_utc")))
      .withColumn("day_of_week", dayofweek(col("hour_utc")))
      .withColumn("month", month(col("hour_utc")))
      .withColumn("year", year(col("hour_utc")))
      .withColumn(
        "season",
        when(col("month").isin(12, 1, 2), lit("Winter"))
          .when(col("month").isin(3, 4, 5), lit("Spring"))
          .when(col("month").isin(6, 7, 8), lit("Summer"))
          .otherwise(lit("Autumn"))
      )
      .withColumn("is_weekend", when(col("day_of_week").isin(1, 7), lit(1)).otherwise(lit(0)))
      .withColumn(
        "is_holiday",
        when(date_format(col("hour_utc"), "MM-dd").isin(FixedHolidayMonthDays: _*), lit(1)).otherwise(lit(0))
      )
      // Causal historical outage features (strictly <= t - 1h or at t for current state)
      .withColumn("lag_1h_outage", coalesce(max("current_outage").over(w1h), lit(0.0)))
      .withColumn("lag_3h_outage", coalesce(max("current_outage").over(w3h), lit(0.0)))
      .withColumn("lag_6h_outage", coalesce(max("current_outage").over(w6h), lit(0.0)))
      .withColumn("lag_12h_outage", coalesce(max("current_outage").over(w12h), lit(0.0)))
      .withColumn("lag_24h_outage", coalesce(max("current_outage").over(w24h), lit(0.0)))
      .withColumn("outage_freq_7d", coalesce(sum("is_active_outage").over(w7d), lit(0L)))
      .withColumn("outage_freq_30d", coalesce(sum("is_active_outage").over(w30d), lit(0L)))
      .withColumn("hist_max_outage", coalesce(max("current_outage").over(wPastAll), col("median_sum"), lit(0.0)))
      .withColumn(
        "last_outage_ts_sec",
        max(when(col("is_active_outage") === 1, col("hour_utc").cast("long"))).over(wPastAll)
      )
      .withColumn(
        "hours_since_last_outage",
        when(col("is_active_outage") === 1, lit(0.0))
          .when(col("last_outage_ts_sec").isNotNull, (col("hour_utc").cast("long") - col("last_outage_ts_sec")) / 3600.0)
          .otherwise(lit(720.0))
      )
      .drop("last_outage_ts_sec")
  }

  def main(args: Array[String]): Unit = {
    val workspaceDir = if (args.nonEmpty) args(0) else new java.io.File(".").getCanonicalPath
    val spark = createSparkSession()

    println(s"[GridPulse Spark+Scala] Starting Phase 2 pipeline in $workspaceDir")

    def resolvePath(filename: String): String = {
      val datasetFile = new java.io.File(s"$workspaceDir/dataset/$filename")
      if (datasetFile.exists()) datasetFile.getAbsolutePath else s"$workspaceDir/$filename"
    }

    val outagePath = resolvePath("Eagle_I_US_2024_with_VTEC_Updated.csv")
    val availPath  = resolvePath("EAGLEI_Source_Record_Availability.csv")
    val nwsPath    = resolvePath("NWS_WARNINGS_COMBINED_data_Updated.csv")

    val outagesDs = loadAndCleanOutages(spark, outagePath).cache()
    val availDs   = loadDailyAvailability(spark, availPath).cache()
    val eventsDf  = extractCountyEventBoundaries(outagesDs).cache()

    println(s"[GridPulse Spark+Scala] Validated outage rows: ${outagesDs.count()}, unique events: ${eventsDf.count()}")

    // Save cleaned interim Parquet tables
    eventsDf.write.mode(SaveMode.Overwrite).parquet(s"$workspaceDir/data/interim/county_outage_events.parquet")
    availDs.write.mode(SaveMode.Overwrite).parquet(s"$workspaceDir/data/interim/daily_source_availability.parquet")

    val nwsDf = loadAndCleanNwsWarnings(spark, nwsPath)
    nwsDf.write.mode(SaveMode.Overwrite).parquet(s"$workspaceDir/data/interim/nws_vtec_warnings_cleaned.parquet")

    spark.stop()
  }
}
