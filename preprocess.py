"""Data preprocessing for stats_420_project.ipynb. Run once before the notebook:

    python preprocess.py            # skips steps whose output already exists
    python preprocess.py --force    # rebuild everything

Steps
1. data/export.csv -> data/processed/events_raw.parquet (typed columns, timestamps parsed as UTC).
2. Journey id for each (customer_id, account_id); journeys are split into N_BUCKETS buckets to limit memory.
3. For each bucket, data/processed/events_clean/bucket_<b>.parquet with one row per (journey, event, timestamp)
   (exact duplicates removed), sorted by time, and the columns the analysis uses:
   journey_id, customer_id, account_id, step, ts, ed_id, n_promos, shipped.
   One promotion is often logged as several rows a fraction of a second apart; a promotion row within
   PROMO_GAP_SECONDS of the previous promotion row of the same journey is dropped, so each promotion counts once.
   Ongoing journeys (no shipment, last activity less than INACTIVE_DAYS before the end of the data, so the
   outcome is not yet known) are dropped; every remaining journey ends in success (shipped) or failure.

The study population (first exits) is built in the notebook with utils.build_exits(p, t0, t1).

Event ids (ed_id) come from data/event-definitions.csv; promotion_created (1) is not in that file.
"""
import os
import sys

import polars as pl

DATA_DIR = "data"
OUT_DIR = f"{DATA_DIR}/processed"
EXPORT_CSV = f"{DATA_DIR}/export.csv"
EVENTS_RAW = f"{OUT_DIR}/events_raw.parquet"
EVENTS_CLEAN = f"{OUT_DIR}/events_clean"
N_BUCKETS = 8                                   # buckets of journeys, to avoid running out of memory
parts = [f"{EVENTS_CLEAN}/bucket_{b}.parquet" for b in range(N_BUCKETS)]
PLOT_DATA = f"{OUT_DIR}/plot_data"                # chart inputs written by the notebook, read by plot_figures.py

KEY = ["customer_id", "account_id"]             # one journey = one (customer, account) pair
PROMO, SHIP, CATALOG = 1, 28, [20, 21]          # promotion_created, order_shipped, catalog mailed / emailed
ORDER, APPROVED = [7, 18], [12, 15]             # place order (web / phone), application approved (web / phone)
DAY_LEVEL = [20, 21, 26, 27, 28, 29]            # events recorded by date only, no clock time
INACTIVE_DAYS = 60                              # no shipment and this many days without activity = failure
PROMO_GAP_SECONDS = 5                           # promotion rows closer than this to the previous one = same promotion


def convert_csv():
    """Select and type the columns of export.csv and write them to parquet"""
    (pl.scan_csv(EXPORT_CSV)
       .select(pl.col("customer_id").cast(pl.Int32),
               pl.col("account_id").cast(pl.Int32),
               pl.col("ed_id").cast(pl.UInt8),
               pl.col("event_timestamp").str.to_datetime("%Y-%m-%dT%H:%M:%S%.fZ", time_zone="UTC").alias("ts"),
               pl.col("journey_steps_until_end").cast(pl.UInt16).alias("raw_step"))
       .sink_parquet(EVENTS_RAW))


def journey_ids():
    """journey_id for each (customer_id, account_id), and its bucket"""
    return (pl.scan_parquet(EVENTS_RAW).select(KEY).unique().sort(KEY)
              .with_row_index("journey_id")
              .with_columns((pl.col("journey_id") % N_BUCKETS).alias("bucket"))
              .collect())


def clean_bucket(journeys, b, data_end):
    """Cleaned events of the journeys in bucket b, without ongoing journeys"""
    ed = pl.col("ed_id")
    return (
        pl.scan_parquet(EVENTS_RAW)
          .join(journeys.filter(pl.col("bucket") == b).drop("bucket").lazy(), on=KEY, how="inner")
          .group_by("journey_id", *KEY, "ed_id", "ts").agg(pl.col("raw_step").min())    # drop exact duplicates
          .sort("journey_id", "ts", "raw_step")
          # drop repeated rows of the same promotion (within PROMO_GAP_SECONDS of the previous promotion row)
          .with_columns(pl.when(ed == PROMO).then(pl.col("ts")).shift(1).forward_fill().over("journey_id").alias("prev_promo_ts"))
          .filter((ed != PROMO) | pl.col("prev_promo_ts").is_null()
                  | (pl.col("ts") - pl.col("prev_promo_ts") > pl.duration(seconds=PROMO_GAP_SECONDS)))
          .with_columns(
              pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("journey_id").alias("step"),
              # promotions up to and including this row
              (ed == PROMO).cum_sum().over("journey_id").cast(pl.UInt16).alias("n_promos"),
              # whether the journey ends in a shipped order
              (ed == SHIP).any().over("journey_id").alias("shipped"),
              # last customer activity (promotions and catalogs are sent by the company, so they do not count)
              pl.when(~ed.is_in([PROMO, *CATALOG])).then(pl.col("ts")).max().over("journey_id").alias("last_active_ts"),
          )
          .with_columns(
              pl.when(pl.col("shipped")).then(pl.lit("success"))
                .when((data_end - pl.col("last_active_ts") >= pl.duration(days=INACTIVE_DAYS)).fill_null(True))
                .then(pl.lit("failure"))
                .otherwise(pl.lit("ongoing")).alias("outcome")
          )
          .filter(pl.col("outcome") != "ongoing")
          .select("journey_id", *KEY, "step", "ts", "ed_id", "n_promos", "shipped")
          .collect()
    )


def main(force=False):
    os.makedirs(EVENTS_CLEAN, exist_ok=True)
    if force or not os.path.isfile(EVENTS_RAW):
        convert_csv()
    raw = pl.scan_parquet(EVENTS_RAW)
    nulls = raw.null_count().collect()
    print(f"events_raw: {raw.select(pl.len()).collect().item():,} rows; missing values per column: {nulls.row(0, named=True)}")

    if force or not all(os.path.isfile(p) for p in parts):
        journeys = journey_ids()
        data_end = raw.select(pl.col("ts").max()).collect().item()
        print(f"journeys: {journeys.height:,}; data end: {data_end}")
        for b in range(N_BUCKETS):
            part = clean_bucket(journeys, b, data_end)
            part.write_parquet(parts[b])
            print(f"bucket {b}: {part.height:,} rows")
            del part
    events = pl.scan_parquet(parts)
    n_kept = events.filter(pl.col("step") == 1).select(pl.len()).collect().item()
    print(f"events_clean: {events.select(pl.len()).collect().item():,} rows, {n_kept:,} journeys (ongoing dropped); "
          f"columns: {events.collect_schema().names()}")

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main(force="--force" in sys.argv)
