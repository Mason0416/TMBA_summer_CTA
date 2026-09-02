# -*- coding: utf-8 -*-
"""Recalculate final G 6->10 strategy using reusable D+1 15:00 engine."""

from pathlib import Path
import importlib.util
import io
import sys

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tsm_ratio_D1_1500_engine as engine


if (getattr(sys.stdout, "encoding", "") or "").lower() not in {"utf-8", "utf8"}:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    elif hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
ETF_FILE = BASE_DIR / "tsm_final_comparison_beforeafter_0050_2018to2026.py"
CLOSE_ENGINE_FILE = BASE_DIR / "tsm_ratio_G_layered_position_v2_insample.py"
CLOSE_CORRECTED_FILE = BASE_DIR / "tsm_ratio_tsmc1000_corrected_boundary_trade.csv"

PERFORMANCE_FILE = BASE_DIR / "tsm_ratio_final_D1_1500_performance.csv"
PERFORMANCE_DISPLAY_FILE = BASE_DIR / "tsm_ratio_final_D1_1500_performance_display.csv"
DIFF_FILE = BASE_DIR / "tsm_ratio_final_D1_1500_close_to_close_diff.csv"
TRADE_LOG_FILE = BASE_DIR / "tsm_ratio_final_D1_1500_trade_log.csv"
CHART_FILE = BASE_DIR / "tsm_ratio_final_D1_1500_three_way_comparison.png"

STRATEGIES = [
    ("G基礎版(固定6成，不加碼)", [60_000_000]),
    ("G+6成起始→10成一次性加碼", [60_000_000, 100_000_000]),
]
PERIODS = ["In-sample", "Out-sample", "全樣本"]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fmt_pct(value):
    return "" if pd.isna(value) else "{:.2%}".format(value)


def fmt_float(value):
    if pd.isna(value):
        return ""
    if np.isinf(value):
        return "inf"
    return "{:.2f}".format(value)


def fmt_ntd(value):
    return "" if pd.isna(value) else "{:,.0f}".format(value)


def fmt_date(value):
    if pd.isna(value) or value is None:
        return ""
    return pd.Timestamp(value).date().isoformat()


def fmt_datetime_1500(value):
    if pd.isna(value) or value is None:
        return ""
    return "{} 15:00".format(pd.Timestamp(value).date().isoformat())


def fmt_decimal(value, digits=6):
    if pd.isna(value):
        return ""
    return ("{:.%df}" % digits).format(value)


def metric_row(label, period, metrics):
    if period == "In-sample":
        note = "依交易進場歸屬；#51邊界交易完整歸In-sample"
    elif period == "Out-sample":
        note = "依交易進場歸屬；排除#51邊界交易尾段"
    else:
        note = "全樣本"
    return {
        "執行口徑": "D+1 15:00夜盤開盤進場/加碼，日線收盤出場",
        "樣本區段": period,
        "策略版本": label,
        "年化報酬": fmt_pct(metrics["年化報酬"]),
        "Sharpe": fmt_float(metrics["Sharpe"]),
        "MaxDD%": fmt_pct(metrics["MaxDD%"]),
        "MaxDD NT$": fmt_ntd(metrics["MaxDD NT$"]),
        "交易次數": metrics["交易次數"],
        "加碼次數": metrics["加碼次數"],
        "Profit Factor": fmt_float(metrics["Profit Factor"]),
        "總淨損益": fmt_ntd(metrics["總淨損益"]),
        "備註": note,
    }


def raw_metric_row(label, period, metrics):
    return {
        "執行口徑": "D+1 15:00夜盤開盤進場/加碼，日線收盤出場",
        "樣本區段": period,
        "策略版本": label,
        "年化報酬": metrics["年化報酬"],
        "Sharpe": metrics["Sharpe"],
        "MaxDD%": metrics["MaxDD%"],
        "MaxDD NT$": metrics["MaxDD NT$"],
        "交易次數": metrics["交易次數"],
        "加碼次數": metrics["加碼次數"],
        "Profit Factor": metrics["Profit Factor"],
        "總淨損益": metrics["總淨損益"],
    }


def parse_pct(value):
    return float(str(value).replace("%", "")) / 100


def parse_ntd(value):
    return float(str(value).replace(",", ""))


def close_to_close_metrics_from_existing():
    close_engine = load_module(CLOSE_ENGINE_FILE, "close_engine")
    daily = (
        pd.read_csv(close_engine.DAILY_FILE, parse_dates=["Date"])
        .set_index("Date")
        .sort_index()
    )
    close_engine.SAMPLE_START = engine.SAMPLE_START
    close_engine.SAMPLE_END = engine.SAMPLE_END
    entry_gate = close_engine.institutional_delta(daily.index, "投信")

    full_rows = {}
    for label, layers in STRATEGIES:
        close_label = (
            "G(6成固定)"
            if layers == [60_000_000]
            else "G+6成起始→10成加碼"
        )
        result = close_engine.backtest(daily, entry_gate, layers)
        full_rows[(label, "全樣本")] = {
            "樣本區段": "全樣本",
            "策略版本": label,
            "年化報酬": result["年化報酬"],
            "Sharpe": result["Sharpe"],
            "MaxDD%": result["MaxDD%"],
            "MaxDD NT$": result["MaxDD NT$"],
            "交易次數": result["交易次數"],
            "加碼次數": result["加碼次數"],
            "Profit Factor": result["Profit Factor"],
            "總淨損益": result["總淨損益"],
            "close策略版本": close_label,
        }

    corrected = pd.read_csv(CLOSE_CORRECTED_FILE)
    rows = {}
    for period in ["In-sample", "Out-sample"]:
        for label, layers in STRATEGIES:
            close_label = (
                "G(6成固定)"
                if layers == [60_000_000]
                else "G+6成起始→10成加碼"
            )
            row = corrected.loc[
                corrected["資料類型"].eq("績效")
                & corrected["樣本區段"].eq(period)
                & corrected["策略版本"].eq(close_label)
            ].iloc[0]
            rows[(label, period)] = {
                "樣本區段": period,
                "策略版本": label,
                "年化報酬": parse_pct(row["年化報酬"]),
                "Sharpe": float(row["Sharpe"]),
                "MaxDD%": parse_pct(row["MaxDD%"]),
                "MaxDD NT$": parse_ntd(row["MaxDD NT$"]),
                "交易次數": int(row["交易次數"]),
                "加碼次數": int(row["加碼次數"]),
                "Profit Factor": float(row["Profit Factor"]),
                "總淨損益": parse_ntd(row["總淨損益"]),
                "close策略版本": close_label,
            }
    rows.update(full_rows)
    return rows


def diff_table(d1_rows, close_rows):
    rows = []
    for d1 in d1_rows:
        key = (d1["策略版本"], d1["樣本區段"])
        close = close_rows[key]
        rows.append(
            {
                "樣本區段": d1["樣本區段"],
                "策略版本": d1["策略版本"],
                "D1_1500_年化報酬": fmt_pct(d1["年化報酬"]),
                "CloseToClose_年化報酬": fmt_pct(close["年化報酬"]),
                "差異_年化報酬百分點": "{:.2f}".format(
                    (d1["年化報酬"] - close["年化報酬"]) * 100
                ),
                "D1_1500_Sharpe": fmt_float(d1["Sharpe"]),
                "CloseToClose_Sharpe": fmt_float(close["Sharpe"]),
                "差異_Sharpe": fmt_float(d1["Sharpe"] - close["Sharpe"]),
                "D1_1500_MaxDD%": fmt_pct(d1["MaxDD%"]),
                "CloseToClose_MaxDD%": fmt_pct(close["MaxDD%"]),
                "差異_MaxDD百分點": "{:.2f}".format(
                    (d1["MaxDD%"] - close["MaxDD%"]) * 100
                ),
                "D1_1500_MaxDD NT$": fmt_ntd(d1["MaxDD NT$"]),
                "CloseToClose_MaxDD NT$": fmt_ntd(close["MaxDD NT$"]),
                "差異_MaxDD NT$": fmt_ntd(d1["MaxDD NT$"] - close["MaxDD NT$"]),
                "D1_1500_交易次數": d1["交易次數"],
                "CloseToClose_交易次數": close["交易次數"],
                "D1_1500_加碼次數": d1["加碼次數"],
                "CloseToClose_加碼次數": close["加碼次數"],
                "D1_1500_總淨損益": fmt_ntd(d1["總淨損益"]),
                "CloseToClose_總淨損益": fmt_ntd(close["總淨損益"]),
                "差異_總淨損益": fmt_ntd(d1["總淨損益"] - close["總淨損益"]),
            }
        )
    return pd.DataFrame(rows)


def trade_log_output(result):
    trades = result["trades"].copy()
    output = pd.DataFrame(
        {
            "交易編號": trades["交易編號"].astype(int),
            "所屬區段": trades["所屬區段"],
            "訊號進場日": trades["訊號進場日"].map(fmt_date),
            "實際進場日(D+1 15:00)": trades["實際進場日(D+1 15:00)"].map(
                fmt_datetime_1500
            ),
            "進場價格": trades["進場價格"].map(lambda x: fmt_decimal(x, 6)),
            "初始曝險口數(6成)": trades["初始曝險口數"].astype(int),
            "加碼訊號日": trades["加碼訊號日"].map(fmt_date),
            "加碼日期(D+1 15:00)": trades["加碼日期(D+1 15:00)"].map(
                fmt_datetime_1500
            ),
            "加碼價格": trades["加碼價格"].map(
                lambda x: "" if pd.isna(x) else fmt_decimal(x, 6)
            ),
            "加碼後總口數": trades["加碼後總口數"].map(
                lambda x: "" if pd.isna(x) else str(int(x))
            ),
            "訊號出場日": trades["訊號出場日"].map(fmt_date),
            "實際出場日": trades["實際出場日"].map(fmt_date),
            "出場價格": trades["出場價格"].map(lambda x: fmt_decimal(x, 6)),
            "該筆交易總損益(NT$)": trades["該筆交易總損益"].round(6),
            "持倉天數": trades["持倉天數"].astype(int),
        }
    )
    return output


def load_0050_pnl(index):
    etf_module = load_module(ETF_FILE, "etf_0050")
    close = etf_module.fetch_0050_adjusted_close(index)
    shares = int(np.floor(engine.INITIAL_CAPITAL / close.iloc[0]))
    pnl = close.diff().fillna(0.0) * shares
    return close, pnl, shares


def metrics_from_pnl(net_pnl):
    net_pnl = net_pnl.astype(float)
    equity = engine.INITIAL_CAPITAL + net_pnl.cumsum()
    ret = net_pnl / engine.INITIAL_CAPITAL
    dd = equity / equity.cummax() - 1
    std = ret.std()
    return {
        "equity": equity,
        "drawdown": dd,
        "Sharpe": np.nan if std == 0 else ret.mean() / std * np.sqrt(engine.TRADING_DAYS),
        "MaxDD%": dd.min(),
        "總淨損益": net_pnl.sum(),
    }


def plot_three_way(fixed_metrics, layered_metrics, etf_metrics):
    mpl.rcParams["font.sans-serif"] = [
        "Arial Unicode MS",
        "PingFang TC",
        "Heiti TC",
        "DejaVu Sans",
    ]
    mpl.rcParams["axes.unicode_minus"] = False

    fixed_eq = fixed_metrics["全樣本"]["equity"]
    layered_eq = layered_metrics["全樣本"]["equity"]
    etf_eq = etf_metrics["equity"]
    diff = layered_eq - fixed_eq

    colors = {
        "fixed": "#2563B8",
        "layered": "#C43B3B",
        "etf": "#6B7280",
        "diff": "#5B2A86",
        "grid": "#D9DCE1",
    }
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15.5, 11.3),
        sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.05, 1.05], "hspace": 0.10},
    )
    fig.patch.set_facecolor("#FAFAF8")
    for ax in axes:
        ax.set_facecolor("#FAFAF8")
        ax.grid(axis="y", color=colors["grid"], linewidth=0.8, alpha=0.75)
        ax.grid(axis="x", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.axvline(
            engine.OUTSAMPLE_START,
            color="#6B7280",
            linewidth=1.1,
            linestyle=(0, (5, 4)),
            alpha=0.9,
        )

    ax_eq, ax_dd, ax_diff = axes
    ax_eq.plot(
        fixed_eq.index,
        fixed_eq / 100_000_000,
        color=colors["fixed"],
        linewidth=2.05,
        label="固定6成 | Sharpe {:.2f} | MaxDD {:.2%}".format(
            fixed_metrics["全樣本"]["Sharpe"],
            fixed_metrics["全樣本"]["MaxDD%"],
        ),
    )
    ax_eq.plot(
        layered_eq.index,
        layered_eq / 100_000_000,
        color=colors["layered"],
        linewidth=2.25,
        label="6成起始→10成 | Sharpe {:.2f} | MaxDD {:.2%}".format(
            layered_metrics["全樣本"]["Sharpe"],
            layered_metrics["全樣本"]["MaxDD%"],
        ),
    )
    ax_eq.plot(
        etf_eq.index,
        etf_eq / 100_000_000,
        color=colors["etf"],
        linewidth=1.85,
        label="Buy & Hold 0050 | Sharpe {:.2f} | MaxDD {:.2%}".format(
            etf_metrics["Sharpe"],
            etf_metrics["MaxDD%"],
        ),
    )
    ax_eq.axhline(1.0, color="#9CA3AF", linewidth=0.9, linestyle="--", alpha=0.7)
    ax_eq.set_ylabel("權益（億元）")
    ax_eq.set_title(
        "D+1 15:00夜盤進場：固定6成 vs 6成起始→10成加碼 vs Buy & Hold 0050",
        fontsize=17,
        fontweight="bold",
        pad=16,
    )
    ax_eq.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        facecolor="#FFFFFF",
        edgecolor="#D5D7DA",
        fontsize=10,
    )
    ax_eq.text(
        engine.OUTSAMPLE_START + pd.Timedelta(days=18),
        ax_eq.get_ylim()[1] * 0.965,
        "Out-sample開始(1000元分界)",
        fontsize=10,
        color="#555B63",
        va="top",
        bbox={"facecolor": "#FAFAF8", "edgecolor": "none", "alpha": 0.92},
    )

    ax_dd.plot(
        fixed_metrics["全樣本"]["drawdown"].index,
        fixed_metrics["全樣本"]["drawdown"] * 100,
        color=colors["fixed"],
        linewidth=1.75,
        label="固定6成",
    )
    ax_dd.plot(
        layered_metrics["全樣本"]["drawdown"].index,
        layered_metrics["全樣本"]["drawdown"] * 100,
        color=colors["layered"],
        linewidth=1.9,
        label="6成起始→10成",
    )
    ax_dd.plot(
        etf_metrics["drawdown"].index,
        etf_metrics["drawdown"] * 100,
        color=colors["etf"],
        linewidth=1.55,
        label="0050",
    )
    ax_dd.axhline(0, color="#777777", linewidth=0.9)
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.legend(
        loc="lower left",
        frameon=True,
        framealpha=0.94,
        facecolor="#FFFFFF",
        edgecolor="#D5D7DA",
        fontsize=9.5,
    )

    ax_diff.plot(
        diff.index,
        diff / 10_000,
        color=colors["diff"],
        linewidth=2.1,
        label="加碼版權益 - 固定6成權益",
    )
    ax_diff.axhline(0, color="#6B7280", linewidth=1.0, linestyle=(0, (5, 4)))
    ax_diff.fill_between(
        diff.index,
        0,
        diff / 10_000,
        where=(diff >= 0),
        color=colors["diff"],
        alpha=0.10,
    )
    ax_diff.set_ylabel("差額（萬元）")
    ax_diff.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.94,
        facecolor="#FFFFFF",
        edgecolor="#D5D7DA",
        fontsize=9.5,
    )
    ax_diff.xaxis.set_major_locator(mdates.YearLocator())
    ax_diff.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_diff.set_xlim(engine.SAMPLE_START, engine.SAMPLE_END)

    fig.text(
        0.125,
        0.018,
        "策略：投信Δ entry_gate；訊號日收盤確認，D+1 15:00夜盤開盤進場/加碼，出場維持訊號日收盤；成本400元/口單邊",
        fontsize=9.5,
        color="#666A70",
    )
    plt.tight_layout(rect=[0, 0.035, 1, 1])
    fig.savefig(CHART_FILE, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    daily = engine.load_daily()
    entry_gate = engine.institutional_delta(daily.index, "投信").gt(0)
    entry_price = engine.load_night_open_1500(daily.index)
    sample_missing = int(entry_price.loc[engine.SAMPLE_START:engine.SAMPLE_END].isna().sum())

    results = {}
    metrics_by_strategy = {}
    raw_rows = []
    display_rows = []
    for label, layers in STRATEGIES:
        result = engine.backtest(daily, entry_gate, layers, entry_price=entry_price)
        results[label] = result
        metrics_by_strategy[label] = {}
        for period in PERIODS:
            metrics = engine.period_metrics(result, period)
            metrics_by_strategy[label][period] = metrics
            raw_rows.append(raw_metric_row(label, period, metrics))
            display_rows.append(metric_row(label, period, metrics))

    performance = pd.DataFrame(raw_rows)
    performance_display = pd.DataFrame(display_rows)
    performance.to_csv(
        PERFORMANCE_FILE, index=False, encoding="utf-8-sig", float_format="%.10f"
    )
    performance_display.to_csv(
        PERFORMANCE_DISPLAY_FILE, index=False, encoding="utf-8-sig"
    )

    close_rows = close_to_close_metrics_from_existing()
    diff = diff_table(raw_rows, close_rows)
    diff.to_csv(DIFF_FILE, index=False, encoding="utf-8-sig")

    layered_label = "G+6成起始→10成一次性加碼"
    trade_log = trade_log_output(results[layered_label])
    if len(trade_log) != metrics_by_strategy[layered_label]["全樣本"]["交易次數"]:
        raise AssertionError("交易明細筆數與績效表不一致。")
    if not np.isclose(
        trade_log["該筆交易總損益(NT$)"].sum(),
        metrics_by_strategy[layered_label]["全樣本"]["總淨損益"],
        atol=1e-3,
    ):
        raise AssertionError("交易明細總損益與績效表不一致。")
    trade_log.to_csv(TRADE_LOG_FILE, index=False, encoding="utf-8-sig")

    sample_index = metrics_by_strategy[layered_label]["全樣本"]["net_pnl"].index
    _, etf_pnl, etf_shares = load_0050_pnl(sample_index)
    etf_metrics = metrics_from_pnl(etf_pnl)
    plot_three_way(
        metrics_by_strategy["G基礎版(固定6成，不加碼)"],
        metrics_by_strategy[layered_label],
        etf_metrics,
    )

    expected_layered = 161_251_369.28992483
    if not np.isclose(
        metrics_by_strategy[layered_label]["全樣本"]["總淨損益"],
        expected_layered,
        atol=1e-6,
    ):
        raise AssertionError("D+1 15:00最終配方未通過既有校準。")

    print("\nD+1 15:00夜盤進場/加碼：最終配方重算完成")
    print("15:00執行價來源：{} 的 15:01 bar open_ratio".format(engine.MINUTE_FILE.name))
    print("全樣本交易日數=1956；15:01缺漏交易日={}天（未影響本次需執行日期）".format(sample_missing))
    print("\n完整績效表")
    print(performance_display.to_string(index=False))
    print("\n與close-to-close差異")
    print(diff[[
        "樣本區段",
        "策略版本",
        "D1_1500_總淨損益",
        "CloseToClose_總淨損益",
        "差異_總淨損益",
        "D1_1500_Sharpe",
        "CloseToClose_Sharpe",
    ]].to_string(index=False))
    print("\n0050建倉股數：{:,} 股（拆分調整後口徑）".format(etf_shares))
    print("已輸出：")
    for path in [
        PERFORMANCE_FILE,
        PERFORMANCE_DISPLAY_FILE,
        DIFF_FILE,
        TRADE_LOG_FILE,
        CHART_FILE,
    ]:
        print(" - {}".format(path.name))


if __name__ == "__main__":
    main()
