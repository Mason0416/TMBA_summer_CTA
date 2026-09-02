# -*- coding: utf-8 -*-
"""Aggregate backward-ratio-adjusted 1m TX data into true trading-day daily bars."""

from pathlib import Path
import hashlib
import io
import sys

import numpy as np
import pandas as pd


if (getattr(sys.stdout, "encoding", "") or "").lower() not in {"utf-8", "utf8"}:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    elif hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
SOURCE_FILE = BASE_DIR / "TX Continuous 1m Post.parquet"
OUTPUT_FILE = BASE_DIR / "TX_daily_true_tradingday_ratio_v2.csv"
METADATA_FILE = BASE_DIR / "TX_daily_true_tradingday_ratio_v2_metadata.txt"

SAMPLE_START = pd.Timestamp("2018-06-05")
SAMPLE_END = pd.Timestamp("2026-06-17")
NIGHT_END_MIN = 5 * 60


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def add_trading_date(df):
    ts = pd.to_datetime(df["ts"])
    tod_min = ts.dt.hour * 60 + ts.dt.minute
    cal_date = ts.dt.normalize()
    is_overnight = tod_min <= NIGHT_END_MIN
    trading_date = cal_date - pd.to_timedelta(is_overnight.astype("int64"), unit="D")
    return df.assign(_trading_date=trading_date, _is_overnight=is_overnight)


def aggregate_daily(df):
    ordered = df.sort_values("ts")
    grouped = ordered.groupby("_trading_date", sort=True)
    ratio_daily = pd.DataFrame(
        {
            "Open": grouped["open_ratio"].first(),
            "High": grouped["high_ratio"].max(),
            "Low": grouped["low_ratio"].min(),
            "Close": grouped["close_ratio"].last(),
            "Volume": grouped["volume"].sum(),
        }
    )
    ratio_daily.index.name = "Date"

    diagnostic = pd.DataFrame(
        {
            "Open_none": grouped["open_none"].first(),
            "High_none": grouped["high_none"].max(),
            "Low_none": grouped["low_none"].min(),
            "Close_none": grouped["close_none"].last(),
            "Open_ratio": grouped["open_ratio"].first(),
            "High_ratio": grouped["high_ratio"].max(),
            "Low_ratio": grouped["low_ratio"].min(),
            "Close_ratio": grouped["close_ratio"].last(),
            "Volume": grouped["volume"].sum(),
            "bars": grouped["ts"].size(),
            "first_ts": grouped["ts"].first(),
            "last_ts": grouped["ts"].last(),
            "first_contract": grouped["contract"].first(),
            "last_contract": grouped["contract"].last(),
            "is_roll": grouped["is_roll"].any(),
            "adj_factor_first": grouped["adj_factor"].first(),
            "adj_factor_last": grouped["adj_factor"].last(),
            "source_trade_date_first": grouped["trade_date"].first(),
            "source_trade_date_last": grouped["trade_date"].last(),
        }
    )
    diagnostic.index.name = "Date"
    return ratio_daily, diagnostic


def roll_continuity_examples(diagnostic, top_n=5):
    diag = diagnostic.copy()
    diag["prev_contract"] = diag["last_contract"].shift(1)
    diag["contract_changed"] = diag["last_contract"].ne(diag["prev_contract"])
    diag["none_ret_pct"] = diag["Close_none"].pct_change()
    diag["ratio_ret_pct"] = diag["Close_ratio"].pct_change()
    diag["none_abs_ret"] = diag["none_ret_pct"].abs()
    diag["ratio_abs_ret"] = diag["ratio_ret_pct"].abs()
    diag["abs_ret_reduction"] = diag["none_abs_ret"] - diag["ratio_abs_ret"]
    candidates = diag.loc[
        diag["contract_changed"].fillna(False) | diag["is_roll"].fillna(False)
    ].copy()
    candidates = candidates.loc[candidates.index >= SAMPLE_START]
    candidates = candidates.sort_values("abs_ret_reduction", ascending=False).head(top_n)

    rows = []
    for date in candidates.index:
        loc = diag.index.get_loc(date)
        lo = max(0, loc - 2)
        hi = min(len(diag), loc + 3)
        window = diag.iloc[lo:hi].copy()
        for idx, row in window.iterrows():
            rows.append(
                {
                    "roll_anchor": date.date().isoformat(),
                    "Date": idx.date().isoformat(),
                    "last_contract": row["last_contract"],
                    "is_roll": bool(row["is_roll"]),
                    "Close_none": row["Close_none"],
                    "none_ret_pct": row["none_ret_pct"],
                    "Close_ratio": row["Close_ratio"],
                    "ratio_ret_pct": row["ratio_ret_pct"],
                    "adj_factor_last": row["adj_factor_last"],
                }
            )
    return pd.DataFrame(rows), candidates


def fmt_pct(value):
    if pd.isna(value):
        return ""
    return "{:.2%}".format(value)


def fmt_num(value):
    if pd.isna(value):
        return ""
    return "{:,.2f}".format(value)


def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError("找不到來源檔：{}".format(SOURCE_FILE))

    columns = [
        "ts",
        "trade_date",
        "session",
        "contract",
        "source",
        "volume",
        "open_none",
        "high_none",
        "low_none",
        "close_none",
        "open_ratio",
        "high_ratio",
        "low_ratio",
        "close_ratio",
        "adj_factor",
        "is_roll",
    ]
    raw = pd.read_parquet(SOURCE_FILE, columns=columns)
    raw["ts"] = pd.to_datetime(raw["ts"])
    raw["trade_date"] = pd.to_datetime(raw["trade_date"])

    with_trading_date = add_trading_date(raw)
    sample_1m = with_trading_date.loc[
        with_trading_date["_trading_date"].between(SAMPLE_START, SAMPLE_END)
    ].copy()
    ratio_daily, diagnostic = aggregate_daily(sample_1m)
    ratio_daily = ratio_daily.loc[SAMPLE_START:SAMPLE_END]
    diagnostic = diagnostic.loc[SAMPLE_START:SAMPLE_END]

    ratio_daily.to_csv(OUTPUT_FILE, encoding="utf-8-sig")

    generated_at = pd.Timestamp.now(tz="Asia/Taipei").strftime("%Y-%m-%d %H:%M:%S %Z")
    metadata = [
        "file=TX_daily_true_tradingday_ratio_v2.csv",
        "generated_at_taipei={}".format(generated_at),
        "source_file={}".format(SOURCE_FILE.name),
        "source_size_bytes={}".format(SOURCE_FILE.stat().st_size),
        "source_sha256={}".format(sha256_file(SOURCE_FILE)),
        "sample_start={}".format(SAMPLE_START.date().isoformat()),
        "sample_end={}".format(SAMPLE_END.date().isoformat()),
        "trading_day_rule=08:45 same calendar date through next day 05:00; ts<=05:00 assigned to previous calendar date",
        "price_columns=open_ratio/high_ratio/low_ratio/close_ratio",
        "adjustment=backward ratio adjustment; historical prices may change after future rolls",
        "rows={}".format(len(ratio_daily)),
        "first_date={}".format(ratio_daily.index.min().date().isoformat()),
        "last_date={}".format(ratio_daily.index.max().date().isoformat()),
    ]
    METADATA_FILE.write_text("\n".join(metadata) + "\n", encoding="utf-8")

    examples, candidates = roll_continuity_examples(diagnostic)
    display_examples = examples.copy()
    for col in ["Close_none", "Close_ratio", "adj_factor_last"]:
        display_examples[col] = display_examples[col].map(fmt_num)
    for col in ["none_ret_pct", "ratio_ret_pct"]:
        display_examples[col] = display_examples[col].map(fmt_pct)

    roll_summary = candidates[
        [
            "last_contract",
            "prev_contract",
            "Close_none",
            "none_ret_pct",
            "Close_ratio",
            "ratio_ret_pct",
            "abs_ret_reduction",
            "adj_factor_last",
        ]
    ].copy()
    for col in ["Close_none", "Close_ratio", "adj_factor_last"]:
        roll_summary[col] = roll_summary[col].map(fmt_num)
    for col in ["none_ret_pct", "ratio_ret_pct", "abs_ret_reduction"]:
        roll_summary[col] = roll_summary[col].map(fmt_pct)

    print("\nratio完整交易日日K已重新聚合")
    print("來源檔：{}".format(SOURCE_FILE.name))
    print("產製時間：{}".format(generated_at))
    print("樣本：{}~{}，完整交易日數={}".format(
        SAMPLE_START.date(), SAMPLE_END.date(), len(ratio_daily)
    ))
    print("1分鐘資料列數：{:,}；聚合後日期範圍：{}~{}".format(
        len(sample_1m),
        ratio_daily.index.min().date(),
        ratio_daily.index.max().date(),
    ))

    print("\n換月日連續性摘要（依未調整close_none跳動被ratio縮小程度排序）")
    print(roll_summary.to_string())

    print("\n換月日前後幾天範例")
    print(display_examples.to_string(index=False))

    print("\n已輸出：{}".format(OUTPUT_FILE.name))
    print("metadata：{}".format(METADATA_FILE.name))


if __name__ == "__main__":
    main()
