# -*- coding: utf-8 -*-
"""D+1 15:00 execution rerun for all 8-element cross-combinations."""

from itertools import combinations
from pathlib import Path
import io
import sys

import numpy as np
import pandas as pd

import tsm_ratio_D1_1500_engine as engine
import tsm_ratio_D1_1500_baseline_windows_insample as d1_baseline
import tsm_ratio_D1_1500_8elements_insample as d1_elements
import tsm_ratio_tsmc1000_8elements_insample as old_elements


if (getattr(sys.stdout, "encoding", "") or "").lower() not in {"utf-8", "utf8"}:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    elif hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "tsm_ratio_D1_1500_full_cross_8elements.csv"

SAMPLE_START = pd.Timestamp("2018-06-05")
SAMPLE_END = pd.Timestamp("2024-07-03")
EXPECTED_SAMPLE_DAYS = 1483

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


def run_combo(daily, night_open, signal):
    return d1_elements.run_strategy(daily, night_open, signal)


def output_row(combo, result, no_1500, boundary_stats):
    trade_count = result["交易次數"]
    return {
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


def main():
    daily = engine.load_daily()
    sample_daily = daily.loc[SAMPLE_START:SAMPLE_END]
    if len(sample_daily) != EXPECTED_SAMPLE_DAYS:
        raise AssertionError(
            "In-sample交易日數不是{}：{}".format(EXPECTED_SAMPLE_DAYS, len(sample_daily))
        )

    night_open = engine.load_night_open_1500(daily.index)
    raw_signals = old_elements.build_signals(daily)
    signals = {
        short_label: raw_signals[long_label]
        for long_label, short_label in SIGNAL_LABEL_MAP.items()
    }

    longonly_result, _, longonly_boundary = d1_elements.run_strategy(daily, night_open)
    if not (
        longonly_result["交易次數"] == 63
        and longonly_boundary["邊界交易數"] == 1
        and np.isclose(longonly_result["Sharpe"], 1.4068, atol=0.0001)
    ):
        raise AssertionError("交易歸屬規則下的Long-only N=20基準未通過校準。")

    rows = []
    for size in range(1, len(ELEMENT_ORDER) + 1):
        for combo in combinations(ELEMENT_ORDER, size):
            result, no_1500, boundary = run_combo(
                daily,
                night_open,
                combined_filter(signals, combo),
            )
            rows.append(output_row(combo, result, no_1500, boundary))

    output = pd.DataFrame(rows)
    if len(output) != 255:
        raise AssertionError("組合數不是255：{}".format(len(output)))

    g_row = output.loc[output["組合內容"].eq("G")].iloc[0]
    if not (
        int(g_row["交易次數"]) == 51
        and int(g_row["邊界交易數"]) == 1
        and np.isclose(float(g_row["_Sharpe_raw"]), 1.5302, atol=0.0001)
    ):
        raise AssertionError("單一G結果未對上交易歸屬後D+1 8元素校準。")

    output = output.sort_values(
        ["_Sharpe_raw", "_總淨損益_raw", "交易次數"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    output.insert(0, "Sharpe排名", np.arange(1, len(output) + 1))

    output = output.drop(columns=["_Sharpe_raw", "_總淨損益_raw"])
    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    top10 = output.head(10)
    low_count = int(output["低於30筆提醒"].ne("").sum())
    no_1500_total = int(output["15:01缺口順延次數"].sum())

    print("D+1 15:00夜盤進場：8元素完整255組交叉測試完成（交易歸屬規則）")
    print("價格來源：{}；15:00執行價：{} 的 15:01 bar open_ratio".format(
        engine.DAILY_FILE.name, engine.MINUTE_FILE.name
    ))
    print("樣本：{}~{}，完整交易日數={}".format(
        SAMPLE_START.date(), SAMPLE_END.date(), len(sample_daily)
    ))
    print("N=20；固定曝險 NT$10,000,000；成本單邊 NT$400/口")
    print("In-sample歸屬規則：依進場日判斷；跨越2024-07-04的交易完整計入In-sample。")
    print("Long-only校準：Sharpe={:.4f}，交易次數={}".format(
        longonly_result["Sharpe"], longonly_result["交易次數"]
    ))
    print("總組合數：{}；交易次數<30組合數：{}；15:01缺口順延總次數：{}".format(
        len(output), low_count, no_1500_total
    ))
    print("\nSharpe前10名")
    print(top10[[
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
    print("\n已輸出：{}".format(OUTPUT_FILE.name))


if __name__ == "__main__":
    main()
