# -*- coding: utf-8 -*-
"""D+1 15:00 full-sample comparison: layered G, fixed 100% G, and 0050."""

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
OUTPUT_CSV = BASE_DIR / "tsm_ratio_D1_1500_three_way_100pct_comparison.csv"
OUTPUT_PNG = BASE_DIR / "tsm_ratio_D1_1500_three_way_100pct_comparison.png"


def load_module(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics_from_pnl(net_pnl, trade_count):
    net_pnl = net_pnl.astype(float)
    equity = engine.INITIAL_CAPITAL + net_pnl.cumsum()
    daily_return = net_pnl / engine.INITIAL_CAPITAL
    drawdown_ntd = equity - equity.cummax()
    drawdown_pct = drawdown_ntd / equity.cummax()
    daily_std = daily_return.std()
    return {
        "equity": equity,
        "drawdown": drawdown_pct,
        "Sharpe": np.nan
        if daily_std == 0 or pd.isna(daily_std)
        else daily_return.mean() / daily_std * np.sqrt(engine.TRADING_DAYS),
        "MaxDD%": drawdown_pct.min(),
        "MaxDD NT$": drawdown_ntd.min(),
        "交易次數": int(trade_count),
        "總淨損益": net_pnl.sum(),
    }


def load_0050_metrics(index):
    etf_module = load_module(ETF_FILE, "etf_0050")
    close_0050 = etf_module.fetch_0050_adjusted_close(index)
    shares = int(np.floor(engine.INITIAL_CAPITAL / close_0050.iloc[0]))
    net_pnl = close_0050.diff().fillna(0.0) * shares
    metrics = metrics_from_pnl(net_pnl, trade_count=1)
    metrics["0050建倉股數"] = shares
    return metrics


def csv_row(label, metrics):
    return {
        "執行口徑": "D+1 15:00夜盤開盤進場/加碼，出場為訊號日收盤；0050為調整收盤價Buy & Hold",
        "樣本": "全樣本(2018-06-05~2026-06-17)",
        "本金": engine.INITIAL_CAPITAL,
        "策略/標的": label,
        "Sharpe": metrics["Sharpe"],
        "MaxDD%": metrics["MaxDD%"] * 100,
        "MaxDD NT$": metrics["MaxDD NT$"],
        "交易次數": metrics["交易次數"],
        "總淨損益": metrics["總淨損益"],
    }


def plot_three_way(layered, fixed100, etf):
    mpl.rcParams["font.sans-serif"] = [
        "Arial Unicode MS",
        "PingFang TC",
        "Heiti TC",
        "DejaVu Sans",
    ]
    mpl.rcParams["axes.unicode_minus"] = False

    colors = {
        "layered": "#C43B3B",
        "fixed100": "#2563B8",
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
        ax.spines["left"].set_color("#A8AAAD")
        ax.spines["bottom"].set_color("#A8AAAD")
        ax.axvline(
            engine.OUTSAMPLE_START,
            color="#6B7280",
            linewidth=1.15,
            linestyle=(0, (5, 4)),
            alpha=0.90,
            zorder=2,
        )

    ax_eq, ax_dd, ax_diff = axes
    series = [
        (
            "6成起始→10成一次性加碼",
            layered,
            colors["layered"],
            2.35,
        ),
        (
            "100%固定曝險",
            fixed100,
            colors["fixed100"],
            2.15,
        ),
        (
            "Buy & Hold 0050",
            etf,
            colors["etf"],
            1.85,
        ),
    ]
    for label, metrics, color, linewidth in series:
        ax_eq.plot(
            metrics["equity"].index,
            metrics["equity"] / 100_000_000,
            color=color,
            linewidth=linewidth,
            label="{} | Sharpe {:.2f} | MaxDD {:.2%}".format(
                label, metrics["Sharpe"], metrics["MaxDD%"]
            ),
        )
        ax_dd.plot(
            metrics["drawdown"].index,
            metrics["drawdown"] * 100,
            color=color,
            linewidth=linewidth - 0.35,
            label=label,
        )

    ax_eq.axhline(1.0, color="#9CA3AF", linewidth=0.9, linestyle="--", alpha=0.7)
    ax_eq.set_ylabel("權益（億元）", fontsize=12)
    ax_eq.set_title(
        "6成起始→10成一次性加碼 vs 100%固定曝險 vs Buy & Hold 0050",
        fontsize=18,
        fontweight="bold",
        pad=17,
        color="#25272A",
    )
    ax_eq.text(
        0,
        1.014,
        "2018-06-05 至 2026-06-17 | N=20 | 期初本金 NT$1 億 | TX ratio調整價格；0050拆分調整收盤價",
        transform=ax_eq.transAxes,
        fontsize=10.5,
        color="#666A70",
        va="bottom",
    )
    ax_eq.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.96,
        facecolor="#FFFFFF",
        edgecolor="#D5D7DA",
        fontsize=10.2,
    )
    ax_eq.text(
        engine.OUTSAMPLE_START + pd.Timedelta(days=18),
        ax_eq.get_ylim()[1] * 0.965,
        "Out-sample開始(1000元分界)",
        fontsize=10.5,
        color="#555B63",
        va="top",
        bbox={
            "boxstyle": "square,pad=0.28",
            "facecolor": "#FAFAF8",
            "edgecolor": "none",
            "alpha": 0.92,
        },
    )

    ax_dd.axhline(0, color="#777777", linewidth=0.9)
    ax_dd.set_ylabel("Drawdown (%)", fontsize=12)
    ax_dd.legend(
        loc="lower left",
        frameon=True,
        framealpha=0.95,
        facecolor="#FFFFFF",
        edgecolor="#D5D7DA",
        fontsize=9.8,
    )

    diff = layered["equity"] - fixed100["equity"]
    ax_diff.plot(
        diff.index,
        diff / 10_000,
        color=colors["diff"],
        linewidth=2.15,
        label="加碼版權益 - 100%固定版權益",
    )
    ax_diff.axhline(0, color="#6B7280", linewidth=1.1, linestyle=(0, (5, 4)))
    ax_diff.fill_between(
        diff.index,
        0,
        diff / 10_000,
        where=(diff >= 0),
        color=colors["diff"],
        alpha=0.10,
        interpolate=True,
    )
    ax_diff.fill_between(
        diff.index,
        0,
        diff / 10_000,
        where=(diff < 0),
        color=colors["layered"],
        alpha=0.08,
        interpolate=True,
    )
    ax_diff.set_ylabel("差額（萬元）", fontsize=12)
    ax_diff.set_xlabel("日期", fontsize=12)
    ax_diff.legend(
        loc="lower left",
        frameon=True,
        framealpha=0.95,
        facecolor="#FFFFFF",
        edgecolor="#D5D7DA",
        fontsize=10,
    )

    ax_diff.xaxis.set_major_locator(mdates.YearLocator())
    ax_diff.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_diff.set_xlim(engine.SAMPLE_START, engine.SAMPLE_END)
    for ax in axes:
        ax.margins(x=0)
        ax.tick_params(colors="#374151", labelsize=10)

    fig.text(
        0.075,
        0.022,
        "策略：投信Δ entry_gate；訊號日收盤確認，D+1 15:00夜盤開盤進場/加碼，出場維持訊號日收盤；成本400元/口單邊",
        fontsize=9.5,
        color="#666A70",
    )
    fig.subplots_adjust(left=0.075, right=0.975, top=0.905, bottom=0.075)
    fig.savefig(OUTPUT_PNG, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    daily = engine.load_daily()
    entry_gate = engine.institutional_delta(daily.index, "投信").gt(0)
    entry_price = engine.load_night_open_1500(daily.index)

    fixed_result = engine.backtest(
        daily,
        entry_gate,
        [engine.FULL_EXPOSURE],
        entry_price=entry_price,
    )
    layered_result = engine.backtest(
        daily,
        entry_gate,
        [60_000_000, engine.FULL_EXPOSURE],
        entry_price=entry_price,
    )
    fixed100 = engine.period_metrics(fixed_result, "全樣本")
    layered = engine.period_metrics(layered_result, "全樣本")
    etf = load_0050_metrics(layered["equity"].index)

    if len(layered["equity"]) != 1956 or len(fixed100["equity"]) != 1956:
        raise AssertionError("期貨策略全樣本交易日數未對上1956。")
    if not layered["equity"].index.equals(fixed100["equity"].index):
        raise AssertionError("加碼版與固定100%權益曲線日期索引不一致。")
    if not layered["equity"].index.equals(etf["equity"].index):
        raise AssertionError("0050權益曲線日期索引未對齊台指期交易日。")
    if layered["交易次數"] != fixed100["交易次數"]:
        raise AssertionError("兩個G策略交易次數不一致。")

    output = pd.DataFrame(
        [
            csv_row("6成起始→10成一次性加碼", layered),
            csv_row("100%固定曝險(不加碼)", fixed100),
            csv_row("Buy & Hold 0050", etf),
        ]
    )
    output.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig", float_format="%.10f")
    plot_three_way(layered, fixed100, etf)

    print("D+1 15:00 三方全樣本比較完成")
    print("輸出CSV：{}".format(OUTPUT_CSV.name))
    print("輸出圖檔：{}".format(OUTPUT_PNG.name))
    print("0050建倉股數：{:,} 股（拆分調整後口徑）".format(etf["0050建倉股數"]))
    print(output.to_string(index=False))
    print(
        "期末差額（加碼版 - 100%固定版）：{:,.10f}".format(
            layered["equity"].iloc[-1] - fixed100["equity"].iloc[-1]
        )
    )


if __name__ == "__main__":
    main()
