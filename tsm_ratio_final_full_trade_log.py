# -*- coding: utf-8 -*-
"""Full trade log for final ratio G 6->10 strategy with D+1 15:00 execution."""

from pathlib import Path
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
DAILY_FILE = BASE_DIR / "TX_daily_true_tradingday_ratio_v2.csv"
MINUTE_FILE = BASE_DIR / "TX Continuous 1m Post.parquet"
OI_FILE = BASE_DIR / "TXF_institutional_OI.csv"
OUTPUT_FILE = BASE_DIR / "tsm_ratio_final_full_trade_log.csv"

SAMPLE_START = pd.Timestamp("2018-06-05")
SAMPLE_END = pd.Timestamp("2026-06-17")
N = 20
DELTA_DAYS = 5
INITIAL_CAPITAL = 100_000_000
CONTRACT_MULTIPLIER = 200
SIDE_COST = 400
START_EXPOSURE = 60_000_000
FULL_EXPOSURE = 100_000_000
EXPECTED_TOTAL_PNL = 161_251_369


def round_half_up(value):
    return int(np.floor(value + 0.5))


def lots_for_exposure(price, exposure):
    return max(round_half_up(exposure / (price * CONTRACT_MULTIPLIER)), 1)


def load_daily():
    daily = (
        pd.read_csv(DAILY_FILE, parse_dates=["Date"])
        .set_index("Date")
        .sort_index()
    )
    sample = daily.loc[SAMPLE_START:SAMPLE_END]
    if len(sample) != 1956:
        raise AssertionError("全樣本完整交易日數不是1956：{}".format(len(sample)))
    return daily


def load_night_open_1500(index):
    minute = pd.read_parquet(
        MINUTE_FILE,
        columns=["ts", "open_ratio"],
        engine="fastparquet",
    )
    minute["ts"] = pd.to_datetime(minute["ts"])
    first_night_bar = minute.loc[
        minute["ts"].dt.hour.eq(15) & minute["ts"].dt.minute.eq(1)
    ].copy()
    first_night_bar["Date"] = first_night_bar["ts"].dt.normalize()
    night_open = (
        first_night_bar.drop_duplicates("Date", keep="first")
        .set_index("Date")["open_ratio"]
        .sort_index()
    )
    return night_open.reindex(index)


def mutual_fund_delta(index):
    oi = pd.read_csv(OI_FILE, parse_dates=["date"])
    sub = oi.loc[oi["institutional_investors"].eq("投信")].set_index("date")
    net_oi = (
        sub["long_open_interest_balance_volume"]
        - sub["short_open_interest_balance_volume"]
    ).reindex(index).ffill()
    return net_oi.diff(DELTA_DAYS)


def fmt_date(value):
    if pd.isna(value) or value is None:
        return ""
    return pd.Timestamp(value).date().isoformat()


def build_trade_log(daily, night_open):
    close = daily["Close"]
    high = daily["High"]
    momentum = close / close.shift(N) - 1
    entry_gate = mutual_fund_delta(daily.index).gt(0)
    initial_signal = momentum.gt(0) & entry_gate
    exit_signal = momentum.lt(0)
    prior_high = high.shift(1).rolling(N, min_periods=N).max()
    breakout = close.gt(prior_high).fillna(False)

    sample_dates = daily.loc[SAMPLE_START:SAMPLE_END].index
    position = 0
    previous_close = np.nan
    pending = None
    trade = None
    trade_rows = []
    daily_net = []

    for date in sample_dates:
        day_close = float(close.at[date])
        net_pnl = 0.0

        if position > 0 and not pd.isna(previous_close):
            net_pnl += position * (day_close - previous_close) * CONTRACT_MULTIPLIER

        if pending is not None:
            execution_price = night_open.get(date, np.nan)
            if pd.isna(execution_price):
                raise AssertionError("缺少15:00執行價：{}".format(date.date()))
            execution_price = float(execution_price)
            desired_lots = lots_for_exposure(execution_price, pending["exposure"])
            added_lots = max(desired_lots - position, 0)
            if added_lots > 0:
                net_pnl += added_lots * (day_close - execution_price) * CONTRACT_MULTIPLIER
                net_pnl -= added_lots * SIDE_COST
                if position == 0:
                    trade = {
                        "交易編號": len(trade_rows) + 1,
                        "訊號進場日": pending["signal_date"],
                        "實際進場日(D+1 15:00)": date,
                        "進場價格": execution_price,
                        "初始口數": added_lots,
                        "加碼日期": None,
                        "加碼價格": np.nan,
                        "加碼後總口數": np.nan,
                        "訊號出場日": None,
                        "實際出場日": None,
                        "出場價格": np.nan,
                        "該筆交易總損益": 0.0,
                        "持倉天數": np.nan,
                    }
                else:
                    trade["加碼日期"] = date
                    trade["加碼價格"] = execution_price
                    trade["加碼後總口數"] = position + added_lots
                position += added_lots
            pending = None

        if position > 0 and bool(exit_signal.get(date, False)):
            net_pnl -= position * SIDE_COST
            trade["訊號出場日"] = date
            trade["實際出場日"] = date
            trade["出場價格"] = day_close
            trade["該筆交易總損益"] += net_pnl
            trade["持倉天數"] = len(
                daily.loc[trade["實際進場日(D+1 15:00)"]:date]
            )
            trade_rows.append(trade)
            trade = None
            position = 0
        else:
            if position > 0:
                trade["該筆交易總損益"] += net_pnl
                if bool(breakout.get(date, False)):
                    pending = {"signal_date": date, "exposure": FULL_EXPOSURE}
            elif bool(initial_signal.get(date, False)):
                pending = {"signal_date": date, "exposure": START_EXPOSURE}

        daily_net.append(net_pnl)
        previous_close = day_close

    if position > 0:
        trade["實際出場日"] = SAMPLE_END
        trade["出場價格"] = float(close.at[SAMPLE_END])
        trade["持倉天數"] = len(daily.loc[trade["實際進場日(D+1 15:00)"]:SAMPLE_END])
        trade_rows.append(trade)

    net = pd.Series(daily_net, index=sample_dates, dtype=float)
    return pd.DataFrame(trade_rows), net


def format_output(trades):
    output = trades.copy()
    for col in [
        "訊號進場日",
        "實際進場日(D+1 15:00)",
        "加碼日期",
        "訊號出場日",
        "實際出場日",
    ]:
        output[col] = output[col].map(fmt_date)
    for col in ["初始口數", "加碼後總口數", "持倉天數"]:
        output[col] = output[col].map(lambda x: "" if pd.isna(x) else int(x))
    for col in ["進場價格", "加碼價格", "出場價格"]:
        output[col] = output[col].map(lambda x: "" if pd.isna(x) else round(float(x), 2))
    output["該筆交易總損益"] = output["該筆交易總損益"].round(0).astype(int)
    return output


def main():
    daily = load_daily()
    night_open = load_night_open_1500(daily.index)
    trades, net = build_trade_log(daily, night_open)
    output = format_output(trades)

    if len(output) != 67:
        raise AssertionError("交易筆數不是67：{}".format(len(output)))
    if not np.isclose(output["該筆交易總損益"].sum(), EXPECTED_TOTAL_PNL, atol=1):
        raise AssertionError(
            "逐筆損益加總未對上D+1 15:00版本：{} vs {}".format(
                output["該筆交易總損益"].sum(), EXPECTED_TOTAL_PNL
            )
        )
    if not np.isclose(net.sum(), EXPECTED_TOTAL_PNL, atol=1):
        raise AssertionError("每日損益加總未對上D+1 15:00版本：{}".format(net.sum()))

    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    insample_count = output.loc[
        pd.to_datetime(output["實際進場日(D+1 15:00)"]).le(pd.Timestamp("2024-04-08"))
    ].shape[0]
    outsample_count = len(output) - insample_count
    add_count = output["加碼日期"].ne("").sum()

    print("\nratio資料源：最終配方完整交易明細")
    print("策略：投信Δ entry_gate + 6成起始→10成一次性加碼，N=20，1億本金")
    print("進場/加碼執行：訊號確認後下一完整交易日15:00")
    print("出場執行：動能轉負訊號日完整交易日收盤")
    print("樣本：{}~{}，交易筆數={}，加碼筆數={}".format(
        SAMPLE_START.date(), SAMPLE_END.date(), len(output), add_count
    ))
    print("依實際進場日切分：In-sample {}筆；Out-sample {}筆".format(
        insample_count, outsample_count
    ))
    print("逐筆損益合計：{:,.0f}".format(output["該筆交易總損益"].sum()))
    print("\n前10筆：")
    print(output.head(10).to_string(index=False))
    print("\n後10筆：")
    print(output.tail(10).to_string(index=False))
    print("\n已輸出：{}".format(OUTPUT_FILE.name))


if __name__ == "__main__":
    main()
