# TMBA暑期CTA — 台指期貨動能策略研究

## 專案簡介
基於Moskowitz, Ooi & Pedersen (2012)時序動能理論，開發台指期貨CTA策略。
核心方法論：建立嚴謹的In-sample/Out-of-sample驗證框架，系統性測試多種濾網，
避免過擬合，最終確定以三大法人籌碼(投信淨部位變化)為核心濾網的配方。

## 完整報告
詳見：`TMBA暑期報告.pdf`

## 核心程式碼結構

### 資料處理
- `aggregate_ratio_tradingday_v2.py`：將原始1分鐘K線資料整合成完整交易日、比例調整價格
- `tsm_ratio_data_integration_check.py`：確認價格資料與三大法人籌碼、選擇權資料的日期對齊

### 回測引擎
- `tsm_ratio_D1_1500_engine.py`：D+1日15:00夜盤進場核心回測引擎

### In-sample驗證流程
- `tsm_ratio_D1_1500_baseline_windows_insample.py`：Baseline與Long-only窗口敏感度測試
- `tsm_ratio_D1_1500_8elements_insample.py`：8個獨立濾網元素測試(ADX、三大法人籌碼、突破訊號等)
- `tsm_ratio_D1_1500_touxin_continuous.py`：投信Δ出場機制測試
- `tsm_ratio_D1_1500_full_cross_8elements.py`：N=20完整255組交叉組合測試
- `tsm_ratio_D1_1500_full_cross_N10_N60.py`：N=10、N=60的255組交叉組合測試

### 最終配方與驗證
- `tsm_ratio_final_D1_1500_recalculate.py`：最終配方完整重算(In-sample/Out-sample)
- `tsm_ratio_D1_1500_final_downturn_comparison.py`：四次系統性下跌對照分析
- `tsm_ratio_D1_1500_three_way_100pct_comparison.py`：策略vs 0050三線對照
- `tsm_ratio_final_full_trade_log.py`：完整交易明細產生腳本

## 方法論重點
- In-sample：2018-06-05~2024-07-03
- Out-sample：2024-07-04~2026-06-17(唯一一次驗證，不回頭調整參數)
- 進場執行：D+1日15:00夜盤開盤價，非簡化收盤價假設
- 邊界交易處理：依進場時間點歸屬，確保Out-sample完全獨立、未受In-sample決策污染

## 已知限制
詳見報告內「已知限制」章節，包含樣本量限制、資料公開限制等
