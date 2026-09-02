# -*- coding: utf-8 -*-
"""D+1 15:00 execution rerun for N=10 and N=60 8-element cross-combinations."""

from itertools import combinations
from pathlib import Path
import io
import sys

import numpy as np
import pandas as pd

import tsm_ratio_D1_1500_engine as engine
import tsm_ratio_D1_1500_baseline_windows_insample as d1_baseline
import tsm_ratio_D1_1500_8elements_insample as d1_elements
import tsm_ratio_tsmc1000_8elements_N10_N60 as old_n_windows


if (getattr(sys.stdout, "encoding", "") or "").lower() not in {"utf-8", "utf8"}:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    elif hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILES = {
    10: BASE_DIR / "tsm_ratio_D1_1500_full_cross_N10.csv",
    60: BASE_DIR / "tsm_ratio_D1_1500_full_cross_N60.csv",
}

SAMPLE_START = pd.Timestamp("2018-06-05")
SAMPLE_END = pd.Timestamp("2024-07-03")
FULL_SAMPLE_END = pd.Timestamp("2026-06-17")
EXPECTED_SAMPLE_DAYS = 1483
WINDOWS = [10, 60]

ELEMENT_ORDER = ["W", "G", "Z", "A", "P", "L", "O", "ADX"]
SIGNAL_LABEL_MAP = {
    "W(外資Δ entry_gate)": "W",
    "G(投信Δ entry_gate)": "G",
    "Z(自營商Δ entry_gate)": "Z",
    "A(突破訊號 entry_gate)": "A",
    "P(PCR OI中性區濾網)": "P",
    "L(流動性濾網5/20)": "L",
    "O(未平倉量趨勢濾網5/20)": "O",
    "ADX(14)>25": "ADX",
}


def filtered_longonly_direction(daily, window, entry_filter=None):
    close = daily["Close"]
    momentum = close / close.shift(window) - 1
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


def combined_filter(signals, elements):
    combined = pd.Series(True, index=next(iter(signals.values())).index)
    for element in elements:
        combined &= signals[element]
    return combined


def run_strategy(daily, night_open, window, entry_filter=None):
    detail, trades = d1_baseline.backtest_direction(
        daily,
        night_open,
        filtered_longonly_direction(daily, window, entry_filter),
        start=SAMPLE_START,
        end=FULL_SAMPLE_END,
    )
    result = d1_elements.attributed_insample_metrics(detail, trades)
    boundary = d1_elements.boundary_stats(detail, trades)
    no_1500 = int(detail["event"].eq("pending_no_1500").sum())
    return result, no_1500, boundary


def output_row(window, combo, result, no_1500, boundary_stats):
    trade_count = result["交易次數"]
    return {
        "N": window,
        "組合內容": "+".join(combo),
        "元素數": len(combo),
        "In-sample歸屬規則": "依進場日歸屬，跨越2024-07-04者完整計入In-sample",
        "年化報酬": fmt_pct(result["年化報酬"]),
        "Sharpe": fmt_float(result["Sharpe"]),
        "MaxDD%": fmt_pct(result["MaxDD%"]),
        "MaxDD NT$": fmt_ntd(result["MaxDD NT$"]),
        "交易次數": trade_count,
        "Profit Factor": fmt_float(result["Profit Factor"]),
        "總淨損益": fmt_ntd(result["總淨損益"]),
        "15:01缺口順延次數": no_1500,
        "邊界交易數": boundary_stats["邊界交易數"],
        "邊界交易編號": boundary_stats["邊界交易編號"],
        "邊界交易尾段損益": fmt_ntd(boundary_stats["邊界交易尾段損益"]),
        "低於30筆提醒": "交易次數<30，統計意義存疑" if trade_count < 30 else "",
        "_Sharpe_raw": result["Sharpe"],
        "_總淨損益_raw": result["總淨損益"],
    }


def run_window(daily, night_open, window):
    raw_signals = old_n_windows.build_signals(daily, breakout_window=window)
    signals = {
        short_label: raw_signals[long_label]
        for long_label, short_label in SIGNAL_LABEL_MAP.items()
    }

    longonly_result, longonly_no_1500, longonly_boundary = run_strategy(
        daily, night_open, window
    )

    rows = []
    for size in range(1, len(ELEMENT_ORDER) + 1):
        for combo in combinations(ELEMENT_ORDER, size):
            result, no_1500, boundary = run_strategy(
                daily,
                night_open,
                window,
                combined_filter(signals, combo),
            )
            rows.append(output_row(window, combo, result, no_1500, boundary))

    output = pd.DataFrame(rows)
    if len(output) != 255:
        raise AssertionError("N={}組合數不是255：{}".format(window, len(output)))

    output = output.sort_values(
        ["_Sharpe_raw", "_總淨損益_raw", "交易次數"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    output.insert(0, "Sharpe排名", np.arange(1, len(output) + 1))
    output = output.drop(columns=["_Sharpe_raw", "_總淨損益_raw"])
    output.to_csv(OUTPUT_FILES[window], index=False, encoding="utf-8-sig")
    return output, longonly_result, longonly_no_1500, longonly_boundary


def main():
    daily = engine.load_daily()
    sample_daily = daily.loc[SAMPLE_START:SAMPLE_END]
    if len(sample_daily) != EXPECTED_SAMPLE_DAYS:
        raise AssertionError(
            "In-sample交易日數不是{}：{}".format(EXPECTED_SAMPLE_DAYS, len(sample_daily))
        )
    night_open = engine.load_night_open_1500(daily.index)

    print("D+1 15:00夜盤進場：N=10/N=60 8元素完整交叉測試（交易歸屬規則）")
    print("價格來源：{}；15:00執行價：{} 的 15:01 bar open_ratio".format(
        engine.DAILY_FILE.name, engine.MINUTE_FILE.name
    ))
    print("樣本：{}~{}，完整交易日數={}".format(
        SAMPLE_START.date(), SAMPLE_END.date(), len(sample_daily)
    ))
    print("固定曝險 NT$10,000,000；成本單邊 NT$400/口")
    print("In-sample歸屬規則：依進場日判斷；跨越2024-07-04的交易完整計入In-sample。")

    for window in WINDOWS:
        output, longonly_result, longonly_no_1500, longonly_boundary = run_window(
            daily, night_open, window
        )
        low_count = int(output["低於30筆提醒"].ne("").sum())
        no_1500_total = int(output["15:01缺口順延次數"].sum())
        boundary_count = int(output["邊界交易數"].gt(0).sum())
        print("\n【N={}】".format(window))
        print(
            "Long-only校準參考：Sharpe={:.4f}，交易次數={}，15:01缺口順延次數={}，邊界交易數={}".format(
                longonly_result["Sharpe"],
                longonly_result["交易次數"],
                longonly_no_1500,
                longonly_boundary["邊界交易數"],
            )
        )
        print("總組合數：{}；交易次數<30組合數：{}；15:01缺口順延總次數={}；有邊界交易組合數={}".format(
            len(output), low_count, no_1500_total, boundary_count
        ))
        print("Sharpe前10名")
        print(output.head(10)[[
            "Sharpe排名",
            "組合內容",
            "元素數",
            "年化報酬",
            "Sharpe",
            "MaxDD%",
            "交易次數",
            "Profit Factor",
            "總淨損益",
            "低於30筆提醒",
        ]].to_string(index=False))
        print("已輸出：{}".format(OUTPUT_FILES[window].name))


if __name__ == "__main__":
    main()
