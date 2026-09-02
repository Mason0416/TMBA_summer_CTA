# -*- coding: utf-8 -*-
"""Downturn comparison for final D+1 15:00 G 6->10 strategy vs TXF buy & hold."""

from pathlib import Path
import io
import sys

import numpy as np
import pandas as pd

import tsm_ratio_D1_1500_engine as engine


if (getattr(sys.stdout, "encoding", "") or "").lower() not in {"utf-8", "utf8"}:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    elif hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "tsm_ratio_D1_1500_final_downturn_comparison.csv"

SAMPLE_START = pd.Timestamp("2018-06-05")
SAMPLE_END = pd.Timestamp("2026-06-17")
INITIAL_CAPITAL = 100_000_000
CONTRACT_MULTIPLIER = 200
SIDE_COST = 400
LAYER_EXPOSURES = [60_000_000, 100_000_000]


def txf_buyhold_pnl(daily):
    close = daily["Close"].loc[SAMPLE_START:SAMPLE_END]
    lots = max(
        int(np.floor(INITIAL_CAPITAL / (close.iloc[0] * CONTRACT_MULTIPLIER) + 0.5)),
        1,
    )
    position = pd.Series(float(lots), index=close.index)
    position.iloc[0] = 0.0
    gross_pnl = position * close.diff().fillna(0.0) * CONTRACT_MULTIPLIER
    cost = position.diff().abs().fillna(0.0) * SIDE_COST
    return gross_pnl - cost, lots


def segment_dates(daily):
    close_2025 = daily["Close"].loc["2025-01-01":"2025-12-31"]
    dd_2025 = close_2025 / close_2025.cummax() - 1
    trough_2025 = dd_2025.idxmin()
    peak_2025 = close_2025.loc[:trough_2025].idxmax()
    return [
        ("2018Q4修正", pd.Timestamp("2018-10-01"), pd.Timestamp("2018-12-31")),
        ("2020Q1疫情", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-31")),
        ("2022空頭年", pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31")),
        ("2025峰谷回檔", peak_2025, trough_2025),
    ]


def segment_result(equity, start, end):
    segment = equity.loc[start:end]
    if len(segment) < 2:
        raise AssertionError("期間交易日不足：{}~{}".format(start.date(), end.date()))
    start_equity = segment.iloc[0]
    end_equity = segment.iloc[-1]
    pnl = end_equity - start_equity
    return start_equity, end_equity, pnl / start_equity, pnl, len(segment)


def fmt_pct(value):
    return "{:.2%}".format(value)


def fmt_ntd(value):
    return "{:,.6f}".format(value)


def main():
    daily = engine.load_daily()
    sample_daily = daily.loc[SAMPLE_START:SAMPLE_END]
    if len(sample_daily) != 1956:
        raise AssertionError("全樣本完整交易日數不是1956：{}".format(len(sample_daily)))

    entry_gate = engine.institutional_delta(daily.index, "投信").gt(0)
    night_open = engine.load_night_open_1500(daily.index)
    final_strategy = engine.backtest(
        daily,
        entry_gate,
        LAYER_EXPOSURES,
        entry_price=night_open,
        start=SAMPLE_START,
        end=SAMPLE_END,
    )
    final_metrics = engine.period_metrics(final_strategy, "全樣本")
    if not (
        final_metrics["交易次數"] == 67
        and final_metrics["加碼次數"] == 30
        and np.isclose(final_metrics["總淨損益"], 161_251_369.28992483, atol=1e-6)
    ):
        raise AssertionError("D+1 15:00最終配方全樣本結果未通過校準。")

    bh_pnl, bh_lots = txf_buyhold_pnl(daily)
    final_pnl = final_strategy["detail"]["net_pnl"]
    bh_equity = INITIAL_CAPITAL + bh_pnl.cumsum()
    final_equity = INITIAL_CAPITAL + final_pnl.cumsum()

    rows = []
    for name, raw_start, raw_end in segment_dates(sample_daily):
        market_close = sample_daily["Close"].loc[raw_start:raw_end]
        start = market_close.index[0]
        end = market_close.index[-1]
        market_return = market_close.iloc[-1] / market_close.iloc[0] - 1
        bh_start, bh_end, bh_return, bh_amount, count = segment_result(
            bh_equity, start, end
        )
        final_start, final_end, final_return, final_amount, final_count = (
            segment_result(final_equity, start, end)
        )
        if count != final_count or count != len(market_close):
            raise AssertionError("期間交易日數不一致：{}".format(name))
        rows.append(
            {
                "期間": name,
                "起始日": start.date().isoformat(),
                "結束日": end.date().isoformat(),
                "交易日數": count,
                "台指跌幅": fmt_pct(market_return),
                "Buy & Hold期初權益": fmt_ntd(bh_start),
                "Buy & Hold期間報酬": fmt_pct(bh_return),
                "Buy & Hold絕對金額": fmt_ntd(bh_amount),
                "最終配方期初權益": fmt_ntd(final_start),
                "最終配方期間報酬": fmt_pct(final_return),
                "最終配方絕對金額": fmt_ntd(final_amount),
            }
        )

    output = pd.DataFrame(rows)
    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("D+1 15:00最終配方：四次系統性下跌期間對照")
    print("價格來源：{}；15:00執行價：{} 的 15:01 bar open_ratio".format(
        engine.DAILY_FILE.name, engine.MINUTE_FILE.name
    ))
    print("樣本：{}~{}，完整交易日數={}".format(
        SAMPLE_START.date(), SAMPLE_END.date(), len(sample_daily)
    ))
    print("Buy & Hold台指期貨固定口數：{} 口".format(bh_lots))
    print(output.to_string(index=False))
    print("已輸出：{}".format(OUTPUT_FILE.name))


if __name__ == "__main__":
    main()
