# -*- coding: utf-8 -*-
"""D+1 15:00 execution rerun for single 8-element filter tests."""

from pathlib import Path
import io
import sys

import numpy as np
import pandas as pd

import tsm_ratio_D1_1500_engine as engine
import tsm_ratio_D1_1500_baseline_windows_insample as d1_baseline
import tsm_ratio_tsmc1000_8elements_insample as old_elements


if (getattr(sys.stdout, "encoding", "") or "").lower() not in {"utf-8", "utf8"}:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    elif hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "tsm_ratio_D1_1500_8elements_insample.csv"

SAMPLE_START = pd.Timestamp("2018-06-05")
SAMPLE_END = pd.Timestamp("2024-07-03")
FULL_SAMPLE_END = pd.Timestamp("2026-06-17")
OUTSAMPLE_START = pd.Timestamp("2024-07-04")
N = 20
EXPECTED_SAMPLE_DAYS = 1483


def filtered_longonly_direction(daily, entry_filter=None):
    close = daily["Close"]
    momentum = close / close.shift(N) - 1
    if entry_filter is None:
        entry_filter = pd.Series(True, index=daily.index)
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


def result_row(label, result, boundary_stats):
    return {
        "策略版本": label,
        "In-sample歸屬規則": "依進場日歸屬，跨越2024-07-04者完整計入In-sample",
        "年化報酬": fmt_pct(result["年化報酬"]),
        "Sharpe": fmt_float(result["Sharpe"]),
        "MaxDD%": fmt_pct(result["MaxDD%"]),
        "MaxDD NT$": fmt_ntd(result["MaxDD NT$"]),
        "交易次數": result["交易次數"],
        "Profit Factor": fmt_float(result["Profit Factor"]),
        "總淨損益": fmt_ntd(result["總淨損益"]),
        "邊界交易數": boundary_stats["邊界交易數"],
        "邊界交易編號": boundary_stats["邊界交易編號"],
        "邊界交易尾段損益": fmt_ntd(boundary_stats["邊界交易尾段損益"]),
    }


def attributed_insample_metrics(detail, trades):
    trades = trades.copy()
    if trades.empty:
        net = detail.loc[SAMPLE_START:SAMPLE_END, "net_pnl"].copy()
        return d1_baseline.metrics(detail.loc[net.index].assign(net_pnl=net), trades)

    trades["entry_date_ts"] = pd.to_datetime(trades["entry_date"])
    trades["exit_date_ts"] = pd.to_datetime(trades["exit_date"])
    attributed = trades.loc[trades["entry_date_ts"].lt(OUTSAMPLE_START)].copy()
    trade_ids = set(attributed["trade_id"].astype(float))
    end = SAMPLE_END
    if not attributed.empty and attributed["exit_date_ts"].notna().any():
        end = max(end, attributed["exit_date_ts"].max())

    metric_detail = detail.loc[SAMPLE_START:end].copy()
    keep = metric_detail["trade_id"].astype(float).isin(trade_ids)
    metric_detail.loc[~keep, "net_pnl"] = 0.0
    return d1_baseline.metrics(metric_detail, attributed.drop(columns=["entry_date_ts", "exit_date_ts"]))


def boundary_stats(detail, trades):
    if trades.empty:
        return {"邊界交易數": 0, "邊界交易編號": "", "邊界交易尾段損益": 0.0}
    t = trades.copy()
    t["entry_date_ts"] = pd.to_datetime(t["entry_date"])
    t["exit_date_ts"] = pd.to_datetime(t["exit_date"])
    boundary = t.loc[
        t["entry_date_ts"].lt(OUTSAMPLE_START)
        & t["exit_date_ts"].ge(OUTSAMPLE_START)
    ].copy()
    ids = set(boundary["trade_id"].astype(float))
    if not ids:
        tail_pnl = 0.0
    else:
        tail = detail.loc[OUTSAMPLE_START:FULL_SAMPLE_END].copy()
        tail_pnl = tail.loc[tail["trade_id"].astype(float).isin(ids), "net_pnl"].sum()
    return {
        "邊界交易數": int(len(boundary)),
        "邊界交易編號": ",".join(str(int(x)) for x in boundary["trade_id"]),
        "邊界交易尾段損益": float(tail_pnl),
    }


def run_strategy(daily, night_open, entry_filter=None):
    detail, trades = d1_baseline.backtest_direction(
        daily,
        night_open,
        filtered_longonly_direction(daily, entry_filter),
        start=SAMPLE_START,
        end=FULL_SAMPLE_END,
    )
    result = attributed_insample_metrics(detail, trades)
    boundary = boundary_stats(detail, trades)
    no_1500 = int(detail["event"].eq("pending_no_1500").sum())
    return result, no_1500, boundary


def main():
    daily = engine.load_daily()
    sample_daily = daily.loc[SAMPLE_START:SAMPLE_END]
    if len(sample_daily) != EXPECTED_SAMPLE_DAYS:
        raise AssertionError(
            "In-sample交易日數不是{}：{}".format(EXPECTED_SAMPLE_DAYS, len(sample_daily))
        )

    night_open = engine.load_night_open_1500(daily.index)
    signals = old_elements.build_signals(daily)

    rows = []
    missing_counts = {}

    baseline_result, no_1500, boundary = run_strategy(daily, night_open)
    missing_counts["Long-only(無濾網)"] = no_1500
    rows.append(result_row("Long-only(無濾網)", baseline_result, boundary))

    for label, signal in signals.items():
        result, no_1500, boundary = run_strategy(daily, night_open, signal)
        rows.append(result_row(label, result, boundary))
        missing_counts[label] = no_1500

    g_row = next(row for row in rows if row["策略版本"] == "G(投信Δ entry_gate)")
    if not (
        int(g_row["交易次數"]) == 51
        and g_row["邊界交易數"] == 1
        and np.isclose(float(g_row["Sharpe"]), 1.5302, atol=0.0001)
    ):
        raise AssertionError("交易歸屬規則下的G結果未通過校準。")

    output = pd.DataFrame(rows)
    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("D+1 15:00夜盤進場：8元素濾網 In-sample 重測完成（交易歸屬規則）")
    print("價格來源：{}；15:00執行價：{} 的 15:01 bar open_ratio".format(
        engine.DAILY_FILE.name, engine.MINUTE_FILE.name
    ))
    print("樣本：{}~{}，完整交易日數={}".format(
        SAMPLE_START.date(), SAMPLE_END.date(), len(sample_daily)
    ))
    print("N=20；固定曝險 NT$10,000,000；成本單邊 NT$400/口")
    print("In-sample歸屬規則：依進場日判斷；跨越2024-07-04的交易完整計入In-sample。")
    if any(missing_counts.values()):
        print("15:01缺口處理：預定執行日無夜盤15:01 bar時，順延至下一個有15:01 open_ratio的交易日15:00。")
        print("缺口次數：{}".format(
            "；".join("{}={}".format(k, v) for k, v in missing_counts.items())
        ))
    print(output.to_string(index=False))
    print("已輸出：{}".format(OUTPUT_FILE.name))


if __name__ == "__main__":
    main()
