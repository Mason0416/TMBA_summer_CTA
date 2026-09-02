# -*- coding: utf-8 -*-
"""D+1 15:00 execution rerun for TSMC1000 In-sample baseline tables."""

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
BASELINE_OUTPUT = BASE_DIR / "tsm_ratio_D1_1500_baseline_N20.csv"
BASELINE_WINDOWS_OUTPUT = BASE_DIR / "tsm_ratio_D1_1500_baseline_windows_full.csv"
WINDOWS_OUTPUT = BASE_DIR / "tsm_ratio_D1_1500_windows_insample.csv"
LONGSHORT_OUTPUT = BASE_DIR / "tsm_ratio_D1_1500_longshort_N20.csv"

SAMPLE_START = pd.Timestamp("2018-06-05")
SAMPLE_END = pd.Timestamp("2024-07-03")
FULL_SAMPLE_END = pd.Timestamp("2026-06-17")
OUTSAMPLE_START = pd.Timestamp("2024-07-04")
WINDOWS = [5, 10, 20, 60]
N_FOR_SPLIT = 20
INITIAL_EXPOSURE = 10_000_000
INITIAL_CAPITAL = 10_000_000
CONTRACT_MULTIPLIER = 200
SIDE_COST = 400
TRADING_DAYS = 252
EXPECTED_SAMPLE_DAYS = 1483


def lots_for_exposure(price):
    return engine.lots_for_exposure(price, INITIAL_EXPOSURE)


def fmt_pct(value):
    return "" if pd.isna(value) else "{:.2%}".format(value)


def fmt_float(value, digits=2):
    if pd.isna(value):
        return ""
    if np.isinf(value):
        return "inf"
    return ("{:.%df}" % digits).format(value)


def fmt_ntd(value):
    return "" if pd.isna(value) else "{:,.6f}".format(value)


def fmt_days(value):
    return "" if pd.isna(value) else "{:.1f} 天".format(value)


def profit_factor(trades):
    if trades is None or trades.empty:
        return np.nan
    pnl = trades["pnl"].astype(float)
    wins = pnl.loc[pnl.gt(0)]
    losses = pnl.loc[pnl.lt(0)]
    if losses.empty:
        return np.inf if not wins.empty else np.nan
    return wins.sum() / abs(losses.sum())


def metrics(detail, trades):
    net_pnl = detail["net_pnl"].astype(float)
    equity = INITIAL_CAPITAL + net_pnl.cumsum()
    daily_return = net_pnl / INITIAL_CAPITAL
    drawdown_ntd = equity - equity.cummax()
    drawdown_pct = equity / equity.cummax() - 1
    years = len(net_pnl) / TRADING_DAYS
    daily_std = daily_return.std()
    return {
        "年化報酬": (equity.iloc[-1] / INITIAL_CAPITAL) ** (1 / years) - 1,
        "Sharpe": np.nan
        if daily_std == 0 or pd.isna(daily_std)
        else daily_return.mean() / daily_std * np.sqrt(TRADING_DAYS),
        "MaxDD%": drawdown_pct.min(),
        "MaxDD NT$": drawdown_ntd.min(),
        "交易次數": int(0 if trades is None else len(trades)),
        "Profit Factor": profit_factor(trades),
        "平均持倉天數": np.nan
        if trades is None or trades.empty
        else trades["holding_days"].mean(),
        "總淨損益": net_pnl.sum(),
    }


def output_metric_row(label, result, window=None, rule_note="日期切分至2024-07-03"):
    row = {
        "策略版本": label,
        "In-sample歸屬規則": rule_note,
        "年化報酬": fmt_pct(result["年化報酬"]),
        "Sharpe": fmt_float(result["Sharpe"]),
        "MaxDD%": fmt_pct(result["MaxDD%"]),
        "MaxDD NT$": fmt_ntd(result["MaxDD NT$"]),
        "交易次數": result["交易次數"],
        "Profit Factor": fmt_float(result["Profit Factor"]),
        "平均持倉天數": fmt_days(result["平均持倉天數"]),
        "總淨損益": fmt_ntd(result["總淨損益"]),
    }
    if window is not None:
        row = {"N": window, **row}
    return row


def attributed_insample_metrics(detail, trades):
    trades = trades.copy()
    if trades.empty:
        net = detail.loc[SAMPLE_START:SAMPLE_END, "net_pnl"].copy()
        return metrics(detail.loc[net.index].assign(net_pnl=net), trades)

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
    return metrics(metric_detail, attributed.drop(columns=["entry_date_ts", "exit_date_ts"]))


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


def output_side_row(detail, trades, side):
    selected = trades.loc[trades["side"].eq(side)].copy()
    side_net = detail["net_pnl"].where(detail["pnl_side"].eq(side), 0.0)
    side_return = side_net / INITIAL_CAPITAL
    daily_std = side_return.std()
    wins = selected.loc[selected["pnl"].gt(0), "pnl"]
    losses = selected.loc[selected["pnl"].lt(0), "pnl"]
    pf = np.nan
    if len(losses) > 0:
        pf = wins.sum() / abs(losses.sum())
    elif len(wins) > 0:
        pf = np.inf
    return {
        "方向": side,
        "交易次數": int(len(selected)),
        "勝率": fmt_pct(len(wins) / len(selected) if len(selected) else np.nan),
        "Profit Factor": fmt_float(pf, digits=4),
        "Sharpe": fmt_float(
            np.nan
            if daily_std == 0 or pd.isna(daily_std)
            else side_return.mean() / daily_std * np.sqrt(TRADING_DAYS),
            digits=4,
        ),
        "平均持倉天數": fmt_days(
            selected["holding_days"].mean() if len(selected) else np.nan
        ),
        "累積損益": fmt_ntd(side_net.sum()),
    }


def make_trade(trade_id, side, signal_date, execution_date, entry_price, lots):
    return {
        "trade_id": trade_id,
        "side": side,
        "signal_entry": signal_date,
        "entry_date": execution_date,
        "entry_price": entry_price,
        "lots": lots,
        "signal_exit": pd.NaT,
        "exit_date": pd.NaT,
        "exit_price": np.nan,
        "pnl": 0.0,
        "holding_days": np.nan,
    }


def close_trade(trade, signal_date, exit_date, exit_price, daily_index):
    trade["signal_exit"] = signal_date
    trade["exit_date"] = exit_date
    trade["exit_price"] = exit_price
    trade["holding_days"] = int(
        ((daily_index >= trade["entry_date"]) & (daily_index <= exit_date)).sum()
    )
    return trade


def backtest_direction(daily, entry_price, desired_direction, start=SAMPLE_START, end=SAMPLE_END):
    close = daily["Close"]
    sample_dates = daily.loc[start:end].index

    position = 0
    previous_close = np.nan
    pending = None
    trade = None
    trade_id = 0
    trades = []
    records = []

    for date in sample_dates:
        day_close = float(close.at[date])
        net_pnl = 0.0
        cost = 0.0
        pnl_side = ""
        event = ""
        current_trade_id = np.nan

        if position != 0 and not pd.isna(previous_close):
            net_pnl += position * (day_close - previous_close) * CONTRACT_MULTIPLIER
            pnl_side = trade["side"]
            current_trade_id = trade["trade_id"]

        if pending is not None:
            execution_price = entry_price.get(date, np.nan)
            if pd.isna(execution_price):
                records.append(
                    {
                        "Date": date,
                        "Close": day_close,
                        "position": position,
                        "net_pnl": net_pnl,
                        "cost": cost,
                        "event": "pending_no_1500",
                        "pnl_side": pnl_side,
                        "trade_id": current_trade_id,
                    }
                )
                previous_close = day_close
                continue
            else:
                execution_price = float(execution_price)
                side = "多單" if pending["direction"] > 0 else "空單"
                lots = lots_for_exposure(execution_price)
                position = pending["direction"] * lots
                trade_id += 1
                trade = make_trade(
                    trade_id,
                    side,
                    pending["signal_date"],
                    date,
                    execution_price,
                    lots,
                )
                entry_pnl = position * (day_close - execution_price) * CONTRACT_MULTIPLIER
                entry_cost = lots * SIDE_COST
                net_pnl += entry_pnl - entry_cost
                cost += entry_cost
                pnl_side = side
                current_trade_id = trade["trade_id"]
                event = "entry_{}".format("long" if pending["direction"] > 0 else "short")
                pending = None

        target_direction = int(desired_direction.at[date])
        if position != 0 and target_direction != int(np.sign(position)):
            exit_cost = abs(position) * SIDE_COST
            net_pnl -= exit_cost
            cost += exit_cost
            pnl_side = trade["side"]
            trade["pnl"] += net_pnl
            current_trade_id = trade["trade_id"]
            trades.append(
                close_trade(trade, date, date, day_close, daily.index)
            )
            event = "exit_{}".format(trade["side"])
            trade = None
            position = 0
            if target_direction != 0:
                pending = {"signal_date": date, "direction": target_direction}
        else:
            if position != 0:
                trade["pnl"] += net_pnl
            elif target_direction != 0 and pending is None:
                pending = {"signal_date": date, "direction": target_direction}

        records.append(
            {
                "Date": date,
                "Close": day_close,
                "position": position,
                "net_pnl": net_pnl,
                "cost": cost,
                "event": event,
                "pnl_side": pnl_side,
                "trade_id": current_trade_id,
            }
        )
        previous_close = day_close

    if position != 0 and trade is not None:
        trades.append(close_trade(trade, end, end, float(close.at[end]), daily.index))

    detail = pd.DataFrame(records).set_index("Date")
    ledger = pd.DataFrame(trades)
    return detail, ledger


def baseline_direction(daily, window):
    close = daily["Close"]
    momentum = close / close.shift(window) - 1
    direction = pd.Series(np.sign(momentum), index=daily.index)
    return direction.replace(0, np.nan).ffill().fillna(0.0).astype(int)


def longonly_direction(daily, window):
    close = daily["Close"]
    momentum = close / close.shift(window) - 1
    active = False
    directions = []
    for date in daily.index:
        if not active and momentum.at[date] > 0:
            active = True
        elif active and momentum.at[date] < 0:
            active = False
        directions.append(1 if active else 0)
    return pd.Series(directions, index=daily.index, dtype=int)


def main():
    daily = engine.load_daily()
    sample_daily = daily.loc[SAMPLE_START:SAMPLE_END]
    if len(sample_daily) != EXPECTED_SAMPLE_DAYS:
        raise AssertionError("In-sample交易日數不是{}：{}".format(EXPECTED_SAMPLE_DAYS, len(sample_daily)))

    night_open = engine.load_night_open_1500(daily.index)

    baseline_detail, baseline_trades = backtest_direction(
        daily, night_open, baseline_direction(daily, N_FOR_SPLIT)
    )
    baseline_no_1500 = int(baseline_detail["event"].eq("pending_no_1500").sum())
    baseline_metrics = metrics(baseline_detail, baseline_trades)
    baseline_output = pd.DataFrame(
        [output_metric_row("Baseline雙向(N=20)", baseline_metrics)]
    )
    baseline_output.to_csv(BASELINE_OUTPUT, index=False, encoding="utf-8-sig")

    baseline_window_rows = []
    baseline_window_no_1500 = {}
    for window in WINDOWS:
        detail, trades = backtest_direction(
            daily, night_open, baseline_direction(daily, window)
        )
        baseline_window_no_1500[window] = int(
            detail["event"].eq("pending_no_1500").sum()
        )
        baseline_window_rows.append(
            output_metric_row(
                "Baseline雙向(N={})".format(window),
                metrics(detail, trades),
                window=window,
            )
        )
    baseline_windows_output = pd.DataFrame(baseline_window_rows)
    baseline_windows_output.to_csv(
        BASELINE_WINDOWS_OUTPUT, index=False, encoding="utf-8-sig"
    )

    window_rows = []
    window_no_1500 = {}
    window_boundary = {}
    for window in WINDOWS:
        detail, trades = backtest_direction(
            daily,
            night_open,
            longonly_direction(daily, window),
            start=SAMPLE_START,
            end=FULL_SAMPLE_END,
        )
        window_no_1500[window] = int(detail["event"].eq("pending_no_1500").sum())
        window_boundary[window] = boundary_stats(detail, trades)
        row = output_metric_row(
            "Long-only(N={})".format(window),
            attributed_insample_metrics(detail, trades),
            window=window,
            rule_note="依進場日歸屬，跨越2024-07-04者完整計入In-sample",
        )
        row["邊界交易數"] = window_boundary[window]["邊界交易數"]
        row["邊界交易編號"] = window_boundary[window]["邊界交易編號"]
        row["邊界交易尾段損益"] = fmt_ntd(window_boundary[window]["邊界交易尾段損益"])
        window_rows.append(row)
    windows_output = pd.DataFrame(window_rows)
    windows_output.to_csv(WINDOWS_OUTPUT, index=False, encoding="utf-8-sig")

    longshort_output = pd.DataFrame(
        [
            output_side_row(baseline_detail, baseline_trades, "多單"),
            output_side_row(baseline_detail, baseline_trades, "空單"),
        ]
    )
    longshort_output.to_csv(LONGSHORT_OUTPUT, index=False, encoding="utf-8-sig")

    side_counts = longshort_output["交易次數"].astype(int).sum()
    side_pnl = (
        longshort_output["累積損益"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .astype(float)
        .sum()
    )
    if side_counts != baseline_metrics["交易次數"]:
        raise AssertionError("多單+空單交易次數不等於Baseline總交易次數。")
    if not np.isclose(side_pnl, baseline_metrics["總淨損益"], atol=1e-5):
        raise AssertionError("多單+空單損益不等於Baseline總損益。")

    print("D+1 15:00夜盤進場重算完成")
    print("價格來源：{}；15:00執行價：{} 的 15:01 bar open_ratio".format(
        engine.DAILY_FILE.name, engine.MINUTE_FILE.name
    ))
    print("樣本：{}~{}，完整交易日數={}".format(
        SAMPLE_START.date(), SAMPLE_END.date(), len(sample_daily)
    ))
    print("固定曝險：NT${:,}；成本：單邊 NT${:,}/口".format(
        INITIAL_EXPOSURE, SIDE_COST
    ))
    if (
        baseline_no_1500
        or any(baseline_window_no_1500.values())
        or any(window_no_1500.values())
    ):
        print("15:01缺口處理：預定執行日無夜盤15:01 bar時，順延至下一個有15:01 open_ratio的交易日15:00。")
        print("缺口次數：Baseline N20={}；Baseline全窗口 {}；Long-only {}".format(
            baseline_no_1500,
            ", ".join("N{}={}".format(k, v) for k, v in baseline_window_no_1500.items()),
            ", ".join("N{}={}".format(k, v) for k, v in window_no_1500.items()),
        ))
    print("\n【1. Baseline雙向策略 N=20】")
    print(baseline_output.to_string(index=False))
    print("\n【1b. Baseline雙向策略 N=5/10/20/60】")
    print(baseline_windows_output.to_string(index=False))
    print("\n【2. Long-only策略 N=5/10/20/60】")
    print("Long-only窗口表採交易歸屬規則：依進場日判斷；跨越2024-07-04的交易完整計入In-sample。")
    print(windows_output.to_string(index=False))
    print("\n【3. Baseline雙向 N=20 多空拆分】")
    print(longshort_output.to_string(index=False))
    print("\n勾稽驗證：")
    print("多單交易次數 + 空單交易次數 = {}，Baseline總交易次數 = {}".format(
        side_counts, baseline_metrics["交易次數"]
    ))
    print("多單損益 + 空單損益 = {:,.6f}，Baseline總損益 = {:,.6f}".format(
        side_pnl, baseline_metrics["總淨損益"]
    ))
    print("\n已輸出：{}, {}, {}".format(
        BASELINE_OUTPUT.name, WINDOWS_OUTPUT.name, LONGSHORT_OUTPUT.name
    ))
    print("另已輸出：{}".format(BASELINE_WINDOWS_OUTPUT.name))


if __name__ == "__main__":
    main()
