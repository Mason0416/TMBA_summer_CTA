# -*- coding: utf-8 -*-
"""D+1 15:00 rerun for mutual-fund delta entry-gate vs continuous exit."""

from pathlib import Path
import io
import sys

import numpy as np
import pandas as pd

import tsm_ratio_D1_1500_baseline_windows_insample as d1_baseline
import tsm_ratio_D1_1500_engine as engine
import tsm_ratio_D1_1500_8elements_insample as d1_elements
import tsm_ratio_tsmc1000_8elements_insample as old_elements


if (getattr(sys.stdout, "encoding", "") or "").lower() not in {"utf-8", "utf8"}:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    elif hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "tsm_ratio_D1_1500_touxin_continuous.csv"

SAMPLE_START = pd.Timestamp("2018-06-05")
SAMPLE_END = pd.Timestamp("2024-07-03")
FULL_SAMPLE_END = pd.Timestamp("2026-06-17")
EXPECTED_SAMPLE_DAYS = 1483
N = 20


def entry_gate_direction(daily, mutual_fund_delta):
    close = daily["Close"]
    momentum = close / close.shift(N) - 1
    active = False
    directions = []
    for date in daily.index:
        if not active:
            if bool(momentum.at[date] > 0) and bool(mutual_fund_delta.at[date] > 0):
                active = True
        elif bool(momentum.at[date] < 0):
            active = False
        directions.append(1 if active else 0)
    return pd.Series(directions, index=daily.index, dtype=int)


def continuous_direction(daily, mutual_fund_delta):
    close = daily["Close"]
    momentum = close / close.shift(N) - 1
    return (
        momentum.gt(0)
        & mutual_fund_delta.gt(0)
    ).astype(int).reindex(daily.index).fillna(0).astype(int)


def fmt_pct(value):
    return "" if pd.isna(value) else "{:.2%}".format(value)


def fmt_float(value, digits=4):
    if pd.isna(value):
        return ""
    if np.isinf(value):
        return "inf"
    return ("{:.%df}" % digits).format(value)


def fmt_ntd(value):
    return "" if pd.isna(value) else "{:,.6f}".format(value)


def fmt_days(value):
    return "" if pd.isna(value) else "{:.1f} 天".format(value)


def run_strategy(daily, night_open, direction):
    detail, trades = d1_baseline.backtest_direction(
        daily,
        night_open,
        direction,
        start=SAMPLE_START,
        end=FULL_SAMPLE_END,
    )
    result = d1_elements.attributed_insample_metrics(detail, trades)
    boundary = d1_elements.boundary_stats(detail, trades)
    no_1500 = int(detail["event"].eq("pending_no_1500").sum())
    return result, no_1500, boundary


def output_row(label, result, no_1500, boundary):
    return {
        "執行口徑": "D+1 15:00夜盤開盤進場，出場為訊號日收盤",
        "In-sample歸屬規則": "依進場日歸屬，跨越2024-07-04者完整計入In-sample",
        "策略版本": label,
        "年化報酬": fmt_pct(result["年化報酬"]),
        "Sharpe": fmt_float(result["Sharpe"]),
        "MaxDD%": fmt_pct(result["MaxDD%"]),
        "MaxDD NT$": fmt_ntd(result["MaxDD NT$"]),
        "交易次數": result["交易次數"],
        "Profit Factor": fmt_float(result["Profit Factor"]),
        "平均持倉天數": fmt_days(result["平均持倉天數"]),
        "總淨損益": fmt_ntd(result["總淨損益"]),
        "15:01缺口順延次數": no_1500,
        "邊界交易數": boundary["邊界交易數"],
        "邊界交易編號": boundary["邊界交易編號"],
        "邊界交易尾段損益": fmt_ntd(boundary["邊界交易尾段損益"]),
    }


def main():
    daily = engine.load_daily()
    sample_daily = daily.loc[SAMPLE_START:SAMPLE_END]
    if len(sample_daily) != EXPECTED_SAMPLE_DAYS:
        raise AssertionError(
            "In-sample交易日數不是{}：{}".format(EXPECTED_SAMPLE_DAYS, len(sample_daily))
        )

    night_open = engine.load_night_open_1500(daily.index)
    signals = old_elements.build_signals(daily)
    mutual_fund_delta_signal = signals["G(投信Δ entry_gate)"]

    # Recompute delta directly for continuous exit, so the exit rule can use <= 0.
    mutual_fund_delta = engine.institutional_delta(daily.index, "投信")

    entry_result, entry_no_1500, entry_boundary = run_strategy(
        daily,
        night_open,
        entry_gate_direction(daily, mutual_fund_delta),
    )
    continuous_result, continuous_no_1500, continuous_boundary = run_strategy(
        daily,
        night_open,
        continuous_direction(daily, mutual_fund_delta),
    )

    signal_direction_result, _, _ = run_strategy(
        daily,
        night_open,
        d1_direction_from_signal(daily, mutual_fund_delta_signal),
    )
    if not np.isclose(signal_direction_result["Sharpe"], entry_result["Sharpe"], atol=1e-12):
        raise AssertionError("G entry_gate訊號與直接delta方向不一致。")

    if not (
        entry_result["交易次數"] == 51
        and entry_boundary["邊界交易數"] == 1
        and np.isclose(entry_result["Sharpe"], 1.5302, atol=0.0001)
        and np.isclose(entry_result["總淨損益"], 11_142_741.610463, atol=1e-6)
    ):
        raise AssertionError("交易歸屬規則下的D+1 15:00 G entry_gate校準未通過。")

    output = pd.DataFrame(
        [
            output_row(
                "G entry_gate(僅進場；出場=動能<0)",
                entry_result,
                entry_no_1500,
                entry_boundary,
            ),
            output_row(
                "G continuous(進場+出場；動能<0或投信Δ≤0)",
                continuous_result,
                continuous_no_1500,
                continuous_boundary,
            ),
        ]
    )
    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("D+1 15:00夜盤進場：投信Δ entry_gate vs continuous 重測完成（交易歸屬規則）")
    print("價格來源：{}；15:00執行價：{} 的 15:01 bar open_ratio".format(
        engine.DAILY_FILE.name, engine.MINUTE_FILE.name
    ))
    print("樣本：{}~{}，完整交易日數={}".format(
        SAMPLE_START.date(), SAMPLE_END.date(), len(sample_daily)
    ))
    print("N=20；固定曝險 NT$10,000,000；成本單邊 NT$400/口")
    print("In-sample歸屬規則：依進場日判斷；跨越2024-07-04的交易完整計入In-sample。")
    print(output.to_string(index=False))
    print("已輸出：{}".format(OUTPUT_FILE.name))


def d1_direction_from_signal(daily, entry_filter):
    close = daily["Close"]
    momentum = close / close.shift(N) - 1
    active = False
    directions = []
    for date in daily.index:
        if not active:
            if bool(momentum.at[date] > 0) and bool(entry_filter.at[date]):
                active = True
        elif bool(momentum.at[date] < 0):
            active = False
        directions.append(1 if active else 0)
    return pd.Series(directions, index=daily.index, dtype=int)


if __name__ == "__main__":
    main()
