# -*- coding: utf-8 -*-
"""Reusable D+1 15:00 night-session entry engine for ratio-adjusted TXF data."""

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

SAMPLE_START = pd.Timestamp("2018-06-05")
SAMPLE_END = pd.Timestamp("2026-06-17")
INSAMPLE_END = pd.Timestamp("2024-07-03")
OUTSAMPLE_START = pd.Timestamp("2024-07-04")
N = 20
DELTA_DAYS = 5
INITIAL_CAPITAL = 100_000_000
FULL_EXPOSURE = 100_000_000
CONTRACT_MULTIPLIER = 200
SIDE_COST = 400
TRADING_DAYS = 252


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


def institutional_delta(daily_index, investor="投信"):
    oi = pd.read_csv(OI_FILE, parse_dates=["date"])
    sub = oi.loc[oi["institutional_investors"].eq(investor)].set_index("date")
    net_oi = (
        sub["long_open_interest_balance_volume"]
        - sub["short_open_interest_balance_volume"]
    ).reindex(daily_index).ffill()
    return net_oi.diff(DELTA_DAYS)


def _new_trade(trade_id, signal_date, execution_date, execution_price, initial_lots):
    return {
        "交易編號": trade_id,
        "訊號進場日": signal_date,
        "實際進場日(D+1 15:00)": execution_date,
        "進場價格": execution_price,
        "初始曝險口數": initial_lots,
        "加碼訊號日": pd.NaT,
        "加碼日期(D+1 15:00)": pd.NaT,
        "加碼價格": np.nan,
        "加碼後總口數": np.nan,
        "訊號出場日": pd.NaT,
        "實際出場日": pd.NaT,
        "出場價格": np.nan,
        "該筆交易總損益": 0.0,
        "持倉天數": np.nan,
        "加碼次數": 0,
    }


def _section_for_entry(entry_date):
    return "Out-sample" if pd.Timestamp(entry_date) >= OUTSAMPLE_START else "In-sample"


def backtest(
    daily,
    entry_gate,
    layer_exposures,
    entry_price=None,
    start=SAMPLE_START,
    end=SAMPLE_END,
):
    if not layer_exposures:
        raise ValueError("layer_exposures must contain at least one exposure.")
    if entry_price is None:
        entry_price = load_night_open_1500(daily.index)

    close = daily["Close"]
    high = daily["High"]
    momentum = close / close.shift(N) - 1
    prior_high = high.shift(1).rolling(N, min_periods=N).max()
    breakout = close.gt(prior_high).fillna(False)

    sample_dates = daily.loc[start:end].index
    position = 0
    previous_close = np.nan
    layer_index = -1
    pending = None
    trade = None
    trade_rows = []
    daily_records = []
    trade_id = 0

    for date in sample_dates:
        day_close = float(close.at[date])
        net_pnl = 0.0
        event = ""
        executed_add_lots = 0
        execution_price = np.nan
        current_trade_id = np.nan

        if position > 0 and not pd.isna(previous_close):
            net_pnl += position * (day_close - previous_close) * CONTRACT_MULTIPLIER
            if trade is not None:
                current_trade_id = trade["交易編號"]

        if pending is not None:
            execution_price = entry_price.get(date, np.nan)
            if pd.isna(execution_price):
                raise AssertionError("缺少D+1 15:00執行價：{}".format(date.date()))
            execution_price = float(execution_price)
            desired_lots = lots_for_exposure(
                execution_price, pending["target_exposure"]
            )
            added_lots = max(desired_lots - position, 0)
            if added_lots > 0:
                net_pnl += (
                    added_lots
                    * (day_close - execution_price)
                    * CONTRACT_MULTIPLIER
                )
                net_pnl -= added_lots * SIDE_COST
                executed_add_lots = added_lots
                if position == 0:
                    trade_id += 1
                    trade = _new_trade(
                        trade_id,
                        pending["signal_date"],
                        date,
                        execution_price,
                        added_lots,
                    )
                    event = "initial_entry"
                else:
                    trade["加碼訊號日"] = pending["signal_date"]
                    trade["加碼日期(D+1 15:00)"] = date
                    trade["加碼價格"] = execution_price
                    trade["加碼後總口數"] = position + added_lots
                    trade["加碼次數"] += 1
                    event = "add_to_{}pct".format(
                        int(
                            pending["target_exposure"]
                            / FULL_EXPOSURE
                            * 100
                        )
                    )
                current_trade_id = trade["交易編號"]
                position += added_lots
                layer_index = pending["target_layer_index"]
            pending = None

        if position > 0 and bool(momentum.get(date, np.nan) < 0):
            net_pnl -= position * SIDE_COST
            if trade is None:
                raise AssertionError("出場時找不到交易台帳：{}".format(date.date()))
            trade["訊號出場日"] = date
            trade["實際出場日"] = date
            trade["出場價格"] = day_close
            trade["該筆交易總損益"] += net_pnl
            trade["持倉天數"] = len(
                daily.loc[trade["實際進場日(D+1 15:00)"]:date]
            )
            current_trade_id = trade["交易編號"]
            trade_rows.append(trade)
            trade = None
            position = 0
            layer_index = -1
            event = "exit_all" if event == "" else event + "|exit_all"
        else:
            if position > 0:
                if trade is None:
                    raise AssertionError("持倉時找不到交易台帳：{}".format(date.date()))
                trade["該筆交易總損益"] += net_pnl
                current_trade_id = trade["交易編號"]
                if (
                    bool(breakout.get(date, False))
                    and layer_index < len(layer_exposures) - 1
                    and pending is None
                ):
                    next_layer_index = layer_index + 1
                    pending = {
                        "signal_date": date,
                        "target_exposure": layer_exposures[next_layer_index],
                        "target_layer_index": next_layer_index,
                    }
            elif (
                bool(momentum.get(date, np.nan) > 0)
                and bool(entry_gate.get(date, False))
                and pending is None
            ):
                pending = {
                    "signal_date": date,
                    "target_exposure": layer_exposures[0],
                    "target_layer_index": 0,
                }

        daily_records.append(
            {
                "Date": date,
                "Close": day_close,
                "position": position,
                "net_pnl": net_pnl,
                "event": event,
                "executed_add_lots": executed_add_lots,
                "execution_price": execution_price,
                "trade_id": current_trade_id,
                "layer_index": layer_index if position > 0 else -1,
            }
        )
        previous_close = day_close

    if position > 0 and trade is not None:
        trade["實際出場日"] = end
        trade["出場價格"] = float(close.at[end])
        trade["持倉天數"] = len(daily.loc[trade["實際進場日(D+1 15:00)"]:end])
        trade_rows.append(trade)

    detail = pd.DataFrame(daily_records).set_index("Date")
    trades = pd.DataFrame(trade_rows)
    if not trades.empty:
        trades["所屬區段"] = trades["實際進場日(D+1 15:00)"].map(_section_for_entry)

    return {
        "detail": detail,
        "trades": trades,
        "entry_price": entry_price,
        "layer_exposures": layer_exposures,
    }


def metrics_from_net_and_trades(net_pnl, trades):
    net_pnl = net_pnl.astype(float)
    equity = INITIAL_CAPITAL + net_pnl.cumsum()
    daily_return = net_pnl / INITIAL_CAPITAL
    years = len(net_pnl) / TRADING_DAYS
    drawdown_ntd = equity - equity.cummax()
    drawdown_pct = drawdown_ntd / equity.cummax()
    daily_std = daily_return.std()

    trade_pnl = (
        pd.Series(dtype=float)
        if trades is None or trades.empty
        else trades["該筆交易總損益"].astype(float)
    )
    wins = trade_pnl.loc[trade_pnl.gt(0)]
    losses = trade_pnl.loc[trade_pnl.lt(0)]
    profit_factor = np.nan
    if len(losses) > 0:
        profit_factor = wins.sum() / abs(losses.sum())
    elif len(wins) > 0:
        profit_factor = np.inf

    return {
        "年化報酬": (equity.iloc[-1] / INITIAL_CAPITAL) ** (1 / years) - 1,
        "Sharpe": np.nan
        if daily_std == 0 or pd.isna(daily_std)
        else daily_return.mean() / daily_std * np.sqrt(TRADING_DAYS),
        "MaxDD%": drawdown_pct.min(),
        "MaxDD NT$": drawdown_ntd.min(),
        "交易次數": int(len(trade_pnl)),
        "加碼次數": int(0 if trades is None or trades.empty else trades["加碼次數"].sum()),
        "Profit Factor": profit_factor,
        "總淨損益": trade_pnl.sum() if len(trade_pnl) else net_pnl.sum(),
        "net_pnl": net_pnl,
        "equity": equity,
        "drawdown": drawdown_pct,
    }


def period_metrics(result, period):
    detail = result["detail"]
    trades = result["trades"].copy()
    if period == "全樣本":
        return metrics_from_net_and_trades(detail["net_pnl"], trades)

    period_trades = trades.loc[trades["所屬區段"].eq(period)].copy()
    period_trade_ids = set(period_trades["交易編號"].astype(float))
    if period == "In-sample":
        end = INSAMPLE_END
        if not period_trades.empty and period_trades["實際出場日"].notna().any():
            end = max(end, period_trades["實際出場日"].max())
        index = detail.loc[SAMPLE_START:end].index
    elif period == "Out-sample":
        index = detail.loc[OUTSAMPLE_START:SAMPLE_END].index
    else:
        raise ValueError("Unknown period: {}".format(period))

    net = detail.loc[index, "net_pnl"].copy()
    trade_ids = detail.loc[index, "trade_id"]
    net.loc[~trade_ids.isin(period_trade_ids)] = 0.0
    return metrics_from_net_and_trades(net, period_trades)
