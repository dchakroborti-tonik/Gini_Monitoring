#!/usr/bin/env python3
"""
Segment-wise PSI / CSI for model monitoring
===========================================

Outputs two BigQuery tables (flat, Power BI friendly):

  1. <dataset>.model_monitoring_psi  - model level   (PSI on the model score `prediction`)
  2. <dataset>.model_monitoring_csi  - feature level (CSI per feature)

Method
------
* Baseline  : Dev_Train rows of the SAME segment.
* Bins      : deciles of the baseline (10/20/.../90th percentiles). The first and
              last bins are open ended. A separate "Missing" bin is added for nulls.
              Categorical features use one bin per baseline category plus "__OTHER__".
* Scored    : Dev_Test and Prod rows, per segment, per month and per week
              (week starts Monday), based on application_date.
* Formula   : sum( (actual% - expected%) * ln(actual% / expected%) ),
              proportions floored at EPSILON to avoid log(0).
* Segment   : modelDisplayName||modelVersionId||trenchCategory||osType

Usage
-----
  # compute and load both tables into BigQuery (full refresh each run)
  python psi_csi_calculation.py

  # compute only, write the two result tables as local CSVs (nothing goes to BigQuery)
  python psi_csi_calculation.py --dry-run --output-dir out

  # use a different source table
  python psi_csi_calculation.py --source-table prj.dataset.table

Source data is read directly from BigQuery (SOURCE_TABLE below). Authentication uses
Application Default Credentials (`gcloud auth application-default login`).
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# CONFIG  (edit here)
# =============================================================================
PROJECT_ID = "prj-prod-dataplatform"
DATASET = "dap_ds_poweruser_playground"
SOURCE_TABLE = f"{PROJECT_ID}.{DATASET}.apps_score_model_sil_v2"  # input data
PSI_TABLE = "apps_score_model_sil_v2_model_monitoring_psi"
CSI_TABLE = "apps_score_model_sil_v2_model_monitoring_csi"

# Column names in the source data
COL_MODEL = "modelDisplayName"
COL_VERSION = "modelVersionId"
COL_TRENCH = "trenchCategory"
COL_OS = "osType"
COL_SCORE = "prediction"  # model score used for the model-level PSI
COL_DATA_SEL = "DataSelection"
COL_DATE = "application_date"
COL_ID = "digitalLoanAccountId"  # used to drop duplicate applications (if present)

BASELINE_LABEL = "Dev_Train"
SCORED_LABELS = ["Dev_Test", "Prod"]
VALID_DATA_SELECTIONS = [BASELINE_LABEL] + SCORED_LABELS

# Features per model. Key = "<modelDisplayName>||<modelVersionId>".
# Add categorical features to the "categorical" list when you have them.
MODEL_FEATURES = {
    "apps_score_model_sil||v2": {
        "numeric": [
            "ml_score",
            "cb_score",
            "dl_score",
            "app_cnt_art_and_design_ever",
            "app_cnt_auto_and_vehicles_ever",
            "app_cnt_beauty_ever",
            "app_cnt_books_and_reference_ever",
            "app_cnt_business_ever",
            "app_cnt_comics_ever",
            "app_cnt_communication_ever",
            "app_cnt_dating_ever",
            "app_cnt_education_ever",
            "app_cnt_entertainment_ever",
            "app_cnt_events_ever",
            "app_cnt_finance_ever",
            "app_cnt_food_and_drink_ever",
            "app_cnt_game_action_ever",
            "app_cnt_game_adventure_ever",
            "app_cnt_game_arcade_ever",
            "app_cnt_game_board_ever",
            "app_cnt_game_card_ever",
            "app_cnt_game_casino_ever",
            "app_cnt_game_casual_ever",
            "app_cnt_game_educational_ever",
            "app_cnt_game_music_ever",
            "app_cnt_game_puzzle_ever",
            "app_cnt_game_racing_ever",
            "app_cnt_game_role_playing_ever",
            "app_cnt_game_simulation_ever",
            "app_cnt_game_sports_ever",
            "app_cnt_game_strategy_ever",
            "app_cnt_game_trivia_ever",
            "app_cnt_game_word_ever",
            "app_cnt_health_and_fitness_ever",
            "app_cnt_house_and_home_ever",
            "app_cnt_libraries_and_demo_ever",
            "app_cnt_lifestyle_ever",
            "app_cnt_maps_and_navigation_ever",
            "app_cnt_medical_ever",
            "app_cnt_music_and_audio_ever",
            "app_cnt_news_and_magazines_ever",
            "app_cnt_parenting_ever",
            "app_cnt_personalization_ever",
            "app_cnt_photography_ever",
            "app_cnt_productivity_ever",
            "app_cnt_shopping_ever",
            "app_cnt_social_ever",
            "app_cnt_sports_ever",
            "app_cnt_tools_ever",
            "app_cnt_travel_and_local_ever",
            "app_cnt_video_players_ever",
            "app_cnt_weather_ever",
            "app_cnt_rated_for_12plus_ever",
            "app_cnt_rated_for_16plus_ever",
            "app_cnt_rated_for_18plus_ever",
            "app_cnt_rated_for_3plus_ever",
            "app_cnt_rated_for_7plus_ever",
            "app_cnt_remote_access_ever",
            "app_cnt_crypto_ever",
            "app_cnt_app_cloner_ever",
            "app_cnt_anon_messanger_ever",
            "app_cnt_call_center_ever",
            "app_cnt_tor_browser_ever",
            "app_cnt_temp_email_ever",
            "app_cnt_loc_spoofer_ever",
            "app_cnt_app_hider_ever",
            "app_cnt_virtual_android_ever",
            "app_cnt_device_id_changer_ever",
            "app_cnt_fake_sms_call_ever",
            "app_cnt_desktop_mobile_bridge_ever",
            "app_cnt_payday_ever",
            "app_cnt_professional_ever",
            "app_cnt_religious_ever",
            "app_cnt_chinese_non_ps_ever",
            "app_cnt_chromium_non_ps_ever",
            "app_cnt_chinese_ever",
            "app_cnt_lite_ever",
            "app_cnt_lite_non_ps_ever",
            "app_cnt_paid_ever",
            "app_cnt_absence_tag_ever",
            "app_cnt_gaming_ever",
            "app_cnt_competitors_ever",
            "app_cnt_competitors_digital_ever",
            "app_cnt_competitors_sil_ever",
            "app_cnt_vpn_ever",
            "app_cnt_gambling_ever",
            "app_cnt_driver_ever",
            "app_cnt_nonsystem_ever",
            "app_cnt_payday_7d",
            "app_cnt_crypto_7d",
            "app_cnt_gambling_7d",
            "app_cnt_absence_tag_7d",
            "app_cnt_driver_7d",
            "app_cnt_paid_7d",
            "app_cnt_chinese_7d",
            "app_cnt_chinese_non_ps_7d",
            "app_cnt_vpn_7d",
            "app_cnt_gaming_7d",
            "app_cnt_finance_7d",
            "app_cnt_competitors_7d",
            "app_cnt_competitors_digital_7d",
            "app_cnt_competitors_sil_7d",
            "app_cnt_payday_30d",
            "app_cnt_crypto_30d",
            "app_cnt_gambling_30d",
            "app_cnt_absence_tag_30d",
            "app_cnt_driver_30d",
            "app_cnt_paid_30d",
            "app_cnt_chinese_30d",
            "app_cnt_chinese_non_ps_30d",
            "app_cnt_vpn_30d",
            "app_cnt_gaming_30d",
            "app_cnt_finance_30d",
            "app_cnt_competitors_30d",
            "app_cnt_competitors_digital_30d",
            "app_cnt_competitors_sil_30d",
            "app_cnt_payday_90d",
            "app_cnt_crypto_90d",
            "app_cnt_gambling_90d",
            "app_cnt_absence_tag_90d",
            "app_cnt_driver_90d",
            "app_cnt_paid_90d",
            "app_cnt_chinese_90d",
            "app_cnt_chinese_non_ps_90d",
            "app_cnt_vpn_90d",
            "app_cnt_gaming_90d",
            "app_cnt_finance_90d",
            "app_cnt_competitors_90d",
            "app_cnt_competitors_digital_90d",
            "app_cnt_competitors_sil_90d",
            "app_cnt_payday_180d",
            "app_cnt_crypto_180d",
            "app_cnt_gambling_180d",
            "app_cnt_absence_tag_180d",
            "app_cnt_driver_180d",
            "app_cnt_paid_180d",
            "app_cnt_chinese_180d",
            "app_cnt_chinese_non_ps_180d",
            "app_cnt_vpn_180d",
            "app_cnt_gaming_180d",
            "app_cnt_finance_180d",
            "app_cnt_competitors_180d",
            "app_cnt_competitors_digital_180d",
            "app_cnt_competitors_sil_180d",
            "app_cnt_payday_365d",
            "app_cnt_crypto_365d",
            "app_cnt_gambling_365d",
            "app_cnt_absence_tag_365d",
            "app_cnt_driver_365d",
            "app_cnt_paid_365d",
            "app_cnt_chinese_365d",
            "app_cnt_chinese_non_ps_365d",
            "app_cnt_vpn_365d",
            "app_cnt_gaming_365d",
            "app_cnt_finance_365d",
            "app_cnt_competitors_365d",
            "app_cnt_competitors_digital_365d",
            "app_cnt_competitors_sil_365d",
            "app_first_banking_install_to_apply_days",
            "app_first_payday_install_to_apply_days",
            "app_last_install_to_apply_days",
            "app_last_payday_install_to_apply_days",
            "app_avg_time_bw_installed_mins_ever",
            "app_median_time_bw_installed_mins_ever",
            "app_avg_time_bw_installed_mins_3d",
            "app_median_time_bw_installed_mins_3d",
            "app_avg_time_bw_installed_mins_7d",
            "app_median_time_bw_installed_mins_7d",
            "app_avg_time_bw_installed_mins_30d",
            "app_median_time_bw_installed_mins_30d",
            "app_first_competitors_install_to_apply_days",
            "app_last_competitors_install_to_apply_days",
            "app_first_competitors_digital_install_to_apply_days",
            "app_first_competitors_sil_install_to_apply_days",
            "app_last_competitors_digital_install_to_apply_days",
            "app_last_competitors_sil_install_to_apply_days",
            "app_vel_payday_30_over_365",
            "app_vel_crypto_30_over_365",
            "app_vel_gambling_30_over_365",
            "app_vel_absence_tag_30_over_365",
            "app_vel_driver_30_over_365",
            "app_vel_paid_30_over_365",
            "app_vel_chinese_30_over_365",
            "app_vel_chinese_non_ps_30_over_365",
            "app_vel_vpn_30_over_365",
            "app_vel_gaming_30_over_365",
            "app_vel_finance_30_over_365",
            "app_vel_competitors_30_over_365",
            "app_vel_competitors_digital_30_over_365",
            "app_vel_competitors_sil_30_over_365",
        ],
        "categorical": [
            "app_first_app_cat",
            "app_last_app_cat",
        ],
    },
}

N_BINS = 10  # deciles
EPSILON = 0.0001  # floor for proportions
MIN_RECORDS = 100  # low_volume_flag if records in a period < MIN_RECORDS
PSI_MODERATE, PSI_SIGNIFICANT = 0.10, 0.25
OTHER_CATEGORY = "__OTHER__"

log = logging.getLogger("psi_csi")


# =============================================================================
# LOAD & CLEAN
# =============================================================================
def load_source(args) -> pd.DataFrame:
    from google.cloud import bigquery

    client = bigquery.Client(project=args.project)
    log.info("Reading BigQuery table %s", args.source_table)
    return client.query(f"SELECT * FROM `{args.source_table}`").to_dataframe()


def clean(df: pd.DataFrame, extra_cols: list[str]) -> pd.DataFrame:
    required = [
        COL_MODEL,
        COL_VERSION,
        COL_TRENCH,
        COL_OS,
        COL_SCORE,
        COL_DATA_SEL,
        COL_DATE,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Source data is missing required columns: {missing}")

    n0 = len(df)
    df = df.copy()

    # DataSelection: trim, keep only the 3 valid values (exact labels)
    df[COL_DATA_SEL] = df[COL_DATA_SEL].astype("string").str.strip()
    bad = ~df[COL_DATA_SEL].isin(VALID_DATA_SELECTIONS)
    if bad.any():
        log.warning(
            "Dropping %d rows with DataSelection not in %s: %s",
            bad.sum(),
            VALID_DATA_SELECTIONS,
            df.loc[bad, COL_DATA_SEL].value_counts(dropna=False).to_dict(),
        )
    df = df[~bad]

    # dates
    df[COL_DATE] = pd.to_datetime(df[COL_DATE], errors="coerce")
    if (
        getattr(df[COL_DATE].dt, "tz", None) is not None
    ):  # TIMESTAMP columns come tz-aware
        df[COL_DATE] = df[COL_DATE].dt.tz_localize(None)
    df[COL_DATE] = df[COL_DATE].dt.normalize()
    bad = df[COL_DATE].isna()
    if bad.any():
        log.warning("Dropping %d rows with null/invalid %s", bad.sum(), COL_DATE)
    df = df[~bad]

    # segment columns
    for c in [COL_MODEL, COL_VERSION, COL_TRENCH, COL_OS]:
        df[c] = df[c].astype("string").str.strip().fillna("Unknown")

    # duplicates
    if COL_ID in df.columns:
        dup = df.duplicated(
            subset=[COL_ID, COL_DATA_SEL, COL_MODEL, COL_VERSION], keep="first"
        )
        if dup.any():
            log.warning("Dropping %d duplicate %s rows", dup.sum(), COL_ID)
        df = df[~dup]

    # numeric conversion -> plain float64 (nulls become NaN). BigQuery returns nullable
    # Int64 / boolean / Float64 / Decimal columns, which NumPy cannot consume directly.
    num_cols = {COL_SCORE} | set(extra_cols)
    for c in sorted(num_cols & set(df.columns)):
        df[c] = to_float(df[c])

    df["segment_name"] = (
        df[COL_MODEL]
        + "||"
        + df[COL_VERSION]
        + "||"
        + df[COL_TRENCH]
        + "||"
        + df[COL_OS]
    )
    df["_model_key"] = df[COL_MODEL] + "||" + df[COL_VERSION]
    log.info("Rows: %d in, %d after cleaning", n0, len(df))
    return df.reset_index(drop=True)


def add_periods(df: pd.DataFrame) -> pd.DataFrame:
    d = df[COL_DATE]
    df["month_start"] = d.dt.to_period("M").dt.start_time
    df["week_start"] = d - pd.to_timedelta(d.dt.weekday, unit="D")  # Monday
    return df


# =============================================================================
# BINNING & METRIC
# =============================================================================
def status(v: float) -> str:
    if pd.isna(v):
        return None
    if v < PSI_MODERATE:
        return "Stable"
    if v < PSI_SIGNIFICANT:
        return "Moderate shift"
    return "Significant shift"


def to_float(s: pd.Series) -> np.ndarray:
    """Any numeric-like column (int, float, nullable Int64/Float64, boolean, Decimal,
    numeric text) -> float64 ndarray with nulls as NaN."""
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)


def numeric_edges(base: pd.Series) -> np.ndarray | None:
    """Decile cut points of the baseline (unique). None if baseline has no values."""
    vals = to_float(base)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return None
    qs = np.linspace(0, 1, N_BINS + 1)[1:-1]
    return np.unique(np.quantile(vals, qs))


def numeric_bin_codes(s: pd.Series, edges: np.ndarray) -> np.ndarray:
    """Bin index 0..len(edges) (right-inclusive), nulls -> len(edges)+1 (Missing)."""
    x = to_float(s)
    codes = np.searchsorted(edges, x, side="left")
    codes = np.where(np.isnan(x), len(edges) + 1, codes)
    return codes


def categorical_bin_codes(s: pd.Series, categories: list[str]) -> np.ndarray:
    """Index of baseline category, unseen -> len(cats) (Other), nulls -> len(cats)+1."""
    str_s = s.astype("string")
    codes = pd.Categorical(str_s, categories=categories).codes.astype(
        int
    )  # -1 = null/unseen
    is_null = str_s.isna().to_numpy(dtype=bool)
    return np.where(
        codes >= 0, codes, np.where(is_null, len(categories) + 1, len(categories))
    )


def psi_value(expected_counts: np.ndarray, actual_counts: np.ndarray) -> float:
    e = np.clip(expected_counts / expected_counts.sum(), EPSILON, None)
    a = np.clip(actual_counts / actual_counts.sum(), EPSILON, None)
    return float(np.sum((a - e) * np.log(a / e)))


def score_variable(seg_df: pd.DataFrame, col: str, is_categorical: bool):
    """
    Returns list of dict rows (one per period_type x period x data_selection) with
    metric value for one variable in one segment. None if baseline unusable.
    """
    base = seg_df[seg_df[COL_DATA_SEL] == BASELINE_LABEL]
    test = seg_df[seg_df[COL_DATA_SEL].isin(SCORED_LABELS)]
    if base.empty or test.empty:
        return None, "no baseline rows" if base.empty else "no Dev_Test/Prod rows"

    if is_categorical:
        cats = base[col].astype("string").dropna().unique().tolist()
        if not cats:
            return None, "baseline is entirely null"
        n_slots = len(cats) + 2
        b_codes = categorical_bin_codes(base[col], cats)
        t_codes = categorical_bin_codes(test[col], cats)
    else:
        edges = numeric_edges(base[col])
        if edges is None:
            return None, "baseline is entirely null"
        n_slots = len(edges) + 2
        b_codes = numeric_bin_codes(base[col], edges)
        t_codes = numeric_bin_codes(test[col], edges)

    expected = np.bincount(b_codes, minlength=n_slots).astype(float)
    n_bins = int((expected[:-1] > 0).sum())  # populated baseline bins (excl. Missing)

    t = test[[COL_DATA_SEL, "month_start", "week_start"]].copy()
    t["_bin"] = t_codes
    t["_null"] = test[col].isna().to_numpy()

    out = []
    for period_type, pcol in (("Monthly", "month_start"), ("Weekly", "week_start")):
        for (sel, pstart), g in t.groupby([COL_DATA_SEL, pcol], sort=True):
            actual = np.bincount(g["_bin"].to_numpy(), minlength=n_slots).astype(float)
            out.append(
                {
                    "period_type": period_type,
                    "period_start_date": pstart.date(),
                    "data_selection": sel,
                    "n_records": int(len(g)),
                    "null_rate": float(g["_null"].mean()),
                    "n_bins": n_bins,
                    "value": psi_value(expected, actual),
                }
            )
    return out, None


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def build_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_ts = datetime.now(timezone.utc)
    psi_rows, csi_rows = [], []

    for seg, seg_df in df.groupby("segment_name", sort=True):
        first = seg_df.iloc[0]
        model_key = first["_model_key"]
        n_base = int((seg_df[COL_DATA_SEL] == BASELINE_LABEL).sum())
        seg_meta = {
            "segment_name": seg,
            "model_display_name": first[COL_MODEL],
            "model_version_id": first[COL_VERSION],
            "trench_category": first[COL_TRENCH],
            "os_type": first[COL_OS],
        }

        def finish(rec: dict, metric: str) -> dict:
            pstart = pd.Timestamp(rec["period_start_date"])
            row = {
                **seg_meta,
                "period_type": rec["period_type"],
                "period_start_date": rec["period_start_date"],
                "year_month": pstart.strftime("%Y-%m"),
                "data_selection": rec["data_selection"],
            }
            return row, rec

        # ---- model level (PSI on prediction)
        res, why = score_variable(seg_df, COL_SCORE, False)
        if res is None:
            log.warning("[%s] PSI skipped: %s", seg, why)
        else:
            for rec in res:
                row, rec = finish(rec, "psi")
                row.update(
                    {
                        "score_name": COL_SCORE,
                        "n_records": rec["n_records"],
                        "n_baseline": n_base,
                        "n_bins": rec["n_bins"],
                        "psi": rec["value"],
                        "psi_status": status(rec["value"]),
                        "low_volume_flag": rec["n_records"] < MIN_RECORDS,
                        "run_timestamp": run_ts,
                    }
                )
                psi_rows.append(row)

        # ---- feature level (CSI)
        feats = MODEL_FEATURES.get(model_key)
        if feats is None:
            log.warning(
                "[%s] model %s not in MODEL_FEATURES: CSI skipped", seg, model_key
            )
            continue
        for kind, cols in (
            ("numeric", feats["numeric"]),
            ("categorical", feats["categorical"]),
        ):
            for col in cols:
                if col not in seg_df.columns:
                    log.warning("[%s] feature %s not in source data: skipped", seg, col)
                    continue
                res, why = score_variable(seg_df, col, kind == "categorical")
                if res is None:
                    log.warning("[%s] CSI skipped for %s: %s", seg, col, why)
                    continue
                for rec in res:
                    row, rec = finish(rec, "csi")
                    row.update(
                        {
                            "feature_name": col,
                            "feature_type": kind,
                            "n_records": rec["n_records"],
                            "n_baseline": n_base,
                            "n_bins": rec["n_bins"],
                            "null_rate": rec["null_rate"],
                            "csi": rec["value"],
                            "csi_status": status(rec["value"]),
                            "low_volume_flag": rec["n_records"] < MIN_RECORDS,
                            "run_timestamp": run_ts,
                        }
                    )
                    csi_rows.append(row)

    psi_cols = [
        "segment_name",
        "model_display_name",
        "model_version_id",
        "trench_category",
        "os_type",
        "period_type",
        "period_start_date",
        "year_month",
        "data_selection",
        "score_name",
        "n_records",
        "n_baseline",
        "n_bins",
        "psi",
        "psi_status",
        "low_volume_flag",
        "run_timestamp",
    ]
    csi_cols = [
        "segment_name",
        "model_display_name",
        "model_version_id",
        "trench_category",
        "os_type",
        "period_type",
        "period_start_date",
        "year_month",
        "data_selection",
        "feature_name",
        "feature_type",
        "n_records",
        "n_baseline",
        "n_bins",
        "null_rate",
        "csi",
        "csi_status",
        "low_volume_flag",
        "run_timestamp",
    ]
    psi_df = pd.DataFrame(psi_rows, columns=psi_cols)
    csi_df = pd.DataFrame(csi_rows, columns=csi_cols)
    for d in (psi_df, csi_df):
        d["period_start_date"] = pd.to_datetime(d["period_start_date"])
        d.sort_values(
            [
                c
                for c in (
                    "segment_name",
                    "feature_name",
                    "period_type",
                    "period_start_date",
                    "data_selection",
                )
                if c in d.columns
            ],
            inplace=True,
            ignore_index=True,
        )
    return psi_df, csi_df


# =============================================================================
# WRITE
# =============================================================================
def write_bigquery(
    df: pd.DataFrame, table: str, project: str, dataset: str, metric_col: str
):
    from google.cloud import bigquery

    S = bigquery.SchemaField
    schema = [
        S("segment_name", "STRING"),
        S("model_display_name", "STRING"),
        S("model_version_id", "STRING"),
        S("trench_category", "STRING"),
        S("os_type", "STRING"),
        S("period_type", "STRING"),
        S("period_start_date", "DATE"),
        S("year_month", "STRING"),
        S("data_selection", "STRING"),
    ]
    if metric_col == "psi":
        schema += [S("score_name", "STRING")]
    else:
        schema += [S("feature_name", "STRING"), S("feature_type", "STRING")]
    schema += [S("n_records", "INT64"), S("n_baseline", "INT64"), S("n_bins", "INT64")]
    if metric_col == "csi":
        schema += [S("null_rate", "FLOAT64")]
    schema += [
        S(metric_col, "FLOAT64"),
        S(f"{metric_col}_status", "STRING"),
        S("low_volume_flag", "BOOL"),
        S("run_timestamp", "TIMESTAMP"),
    ]

    out = df.copy()
    out["period_start_date"] = out["period_start_date"].dt.date
    client = bigquery.Client(project=project)
    table_id = f"{project}.{dataset}.{table}"
    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,  # full refresh, rerun safe
        clustering_fields=["segment_name", "period_type"],
    )
    client.load_table_from_dataframe(out, table_id, job_config=job_config).result()
    log.info("Loaded %d rows into %s", len(out), table_id)


# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Segment-wise PSI/CSI for model monitoring")
    p.add_argument(
        "--source-table",
        default=SOURCE_TABLE,
        help="input table: project.dataset.table",
    )
    p.add_argument("--project", default=PROJECT_ID)
    p.add_argument(
        "--dataset",
        default=DATASET,
        help="dataset the two result tables are written to",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="write result CSVs locally instead of BigQuery",
    )
    p.add_argument("--output-dir", default=".", help="folder for dry-run CSVs")
    return p.parse_args()


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args()

    raw = load_source(args)
    feature_cols = sorted({f for m in MODEL_FEATURES.values() for f in m["numeric"]})
    df = add_periods(clean(raw, feature_cols))
    # categorical columns stay as text; make sure every configured feature column exists
    log.info("Segments: %s", sorted(df["segment_name"].unique()))
    log.info("Rows by DataSelection: %s", df[COL_DATA_SEL].value_counts().to_dict())
    if not (df[COL_DATA_SEL] == "Prod").any():
        log.warning("No Prod rows in the source data")

    psi_df, csi_df = build_tables(df)
    log.info("PSI rows: %d | CSI rows: %d", len(psi_df), len(csi_df))
    if psi_df.empty:
        log.error("No PSI rows produced - nothing to write")
        sys.exit(1)

    if args.dry_run:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        psi_df.to_csv(out / f"{PSI_TABLE}.csv", index=False)
        csi_df.to_csv(out / f"{CSI_TABLE}.csv", index=False)
        log.info(
            "Dry run: wrote %s and %s to %s",
            f"{PSI_TABLE}.csv",
            f"{CSI_TABLE}.csv",
            out.resolve(),
        )
    else:
        write_bigquery(psi_df, PSI_TABLE, args.project, args.dataset, "psi")
        write_bigquery(csi_df, CSI_TABLE, args.project, args.dataset, "csi")


if __name__ == "__main__":
    main()
