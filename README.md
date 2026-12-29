# TMBA Summer CTA — TAIEX Futures Momentum Strategy

## Overview
A CTA strategy on TAIEX futures based on the time-series momentum theory of Moskowitz, Ooi & Pedersen (2012).
Core method: a strict in-sample / out-of-sample framework, systematic tests of many filters to avoid overfitting, and a final recipe that uses institutional flows (the change in investment-trust net open interest) as its core filter.

## Final recipe
- **Signal:** 20-day momentum (`Close / Close 20 days ago − 1`) on ratio-adjusted continuous daily bars; long only.
- **Entry filter:** investment-trust net open interest (long − short) up over the last 5 days.
- **Exit:** momentum below 0.
- **Sizing:** open at 60% of NT$100M exposure; add once to 100% when the close breaks the prior 20-day high.
- **Execution:** signal confirmed at the daily close; entries and adds at the D+1 15:00 night-session open.
- **Costs:** NT$800 per contract round trip (fees, futures tax and slippage, conservative).

## Results
| Sample | Annual return | Sharpe | Max drawdown | Trades | Profit factor |
|---|---|---|---|---|---|
| In-sample (2018-06-05 → 2024-07-03) | 12.33% | 1.47 | −6.02% | 51 | 5.72 |
| Out-of-sample (2024-07-04 → 2026-06-17) | 29.29% | 1.74 | −9.02% | 16 | 7.30 |

Returns are concentrated in a few strong trends: removing the 3 best trades lowers the in-sample Sharpe to 0.78 and the out-of-sample Sharpe to −0.60. The out-of-sample test is a directional check, not a high-confidence result.

## Code layout

### Data processing
- `aggregate_ratio_tradingday_v2.py`: aggregates raw 1-minute bars into full trading days with ratio-adjusted prices
- `tsm_ratio_data_integration_check.py`: checks date alignment between prices, institutional open interest and options data

### Backtest engine
- `tsm_ratio_D1_1500_engine.py`: core backtest engine with entry at the D+1 15:00 night-session open

### In-sample validation
- `tsm_ratio_D1_1500_baseline_windows_insample.py`: baseline and long-only window sensitivity
- `tsm_ratio_D1_1500_8elements_insample.py`: tests of 8 independent filters (ADX, institutional flows, breakout, etc.)
- `tsm_ratio_D1_1500_touxin_continuous.py`: tests an investment-trust-flow exit rule
- `tsm_ratio_D1_1500_full_cross_8elements.py`: all 255 filter combinations for N=20
- `tsm_ratio_D1_1500_full_cross_N10_N60.py`: all 255 combinations for N=10 and N=60

### Final recipe and validation
- `tsm_ratio_final_D1_1500_recalculate.py`: full recalculation of the final recipe (in-sample / out-of-sample)
- `tsm_ratio_D1_1500_final_downturn_comparison.py`: comparison across four market drawdowns
- `tsm_ratio_D1_1500_three_way_100pct_comparison.py`: strategy vs 0050 three-way comparison
- `tsm_ratio_final_full_trade_log.py`: builds the full trade log

## Methodology
- In-sample: 2018-06-05 → 2024-07-03
- Out-of-sample: 2024-07-04 → 2026-06-17 (run once, with no parameter changes afterwards)
- Execution: entry at the D+1 15:00 night-session open, not a simplified close-price assumption
- Boundary trades are assigned by entry time, so the out-of-sample period is independent and untouched by in-sample decisions

## Known limitations
1. **Trading costs:** NT$800 per contract round trip is a conservative estimate and does not model actual slippage; the add-on version trades more often (25 adds in-sample, 5 out-of-sample) and is more sensitive to costs.
2. **Small out-of-sample sample:** only 473 trading days and 16 trades, so the out-of-sample result is a directional check, not a high-confidence statistical conclusion.
3. **Investment-trust flow data:** the TAIFEX figure covers all investment trusts and cannot separate passive ETF hedging from active directional positions.
4. **Leverage:** the add-on step scales exposure rather than improving efficiency; users must judge the absolute exposure and drawdown they can bear.
