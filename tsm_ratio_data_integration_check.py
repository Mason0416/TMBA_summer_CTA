# -*- coding: utf-8 -*-
"""Integration checks for ratio-adjusted trading-day price data."""

from pathlib import Path
import io
import sys

import pandas as pd


if (getattr(sys.stdout, "encoding", "") or "").lower() not in {"utf-8", "utf8"}:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    elif hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
PRICE_FILE = BASE_DIR / "TX_daily_true_tradingday_ratio_v2.csv"
PRICE_METADATA_FILE = BASE_DIR / "TX_daily_true_tradingday_ratio_v2_metadata.txt"
OLD_PRICE_FILE = BASE_DIR / "TXF_daily_true_tradingday.csv"
INSTITUTIONAL_FILE = BASE_DIR / "TXF_institutional_OI.csv"
PCR_FILE = BASE_DIR / "TXO_pcr_oi_2018to2026.csv"
OUTPUT_FILE = BASE_DIR / "tsm_ratio_data_integration_check.csv"

SAMPLE_START = pd.Timestamp("2018-06-05")
SAMPLE_END = pd.Timestamp("2026-06-17")
INSAMPLE_START = pd.Timestamp("2018-06-05")
INSAMPLE_END = pd.Timestamp("2024-04-08")
OUTSAMPLE_START = pd.Timestamp("2024-04-09")
OUTSAMPLE_END = pd.Timestamp("2026-06-17")
TSMC_800_DATE = pd.Timestamp("2024-04-09")
MISSING_SPECIAL_DATE = pd.Timestamp("2021-10-24")


def date_list(dates, limit=10):
    dates = list(pd.to_datetime(dates).sort_values())
    if not dates:
        return ""
    rendered = [date.date().isoformat() for date in dates[:limit]]
    if len(dates) > limit:
        rendered.append("...(+{} more)".format(len(dates) - limit))
    return ", ".join(rendered)


def metadata_value(key):
    if not PRICE_METADATA_FILE.exists():
        return ""
    for line in PRICE_METADATA_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1]
    return ""


def main():
    price = (
        pd.read_csv(PRICE_FILE, parse_dates=["Date"])
        .set_index("Date")
        .sort_index()
    )
    sample_price = price.loc[SAMPLE_START:SAMPLE_END]
    old_price = (
        pd.read_csv(OLD_PRICE_FILE, parse_dates=["Date"])
        .set_index("Date")
        .sort_index()
        .loc[SAMPLE_START:SAMPLE_END]
    )

    institutional = pd.read_csv(INSTITUTIONAL_FILE, parse_dates=["date"])
    institutional_dates = pd.DatetimeIndex(
        sorted(institutional["date"].dropna().unique())
    )
    institutional_sample_dates = institutional_dates[
        (institutional_dates >= SAMPLE_START) & (institutional_dates <= SAMPLE_END)
    ]
    institutional_price_missing = sample_price.index.difference(institutional_dates)
    institutional_extra_vs_price = institutional_sample_dates.difference(sample_price.index)

    investor_status = []
    for investor in ["外資", "投信", "自營商"]:
        sub_dates = pd.DatetimeIndex(
            sorted(
                institutional.loc[
                    institutional["institutional_investors"].eq(investor), "date"
                ].dropna().unique()
            )
        )
        missing = sample_price.index.difference(sub_dates)
        investor_status.append(
            "{} missing on price calendar={}".format(investor, len(missing))
        )

    pcr = pd.read_csv(PCR_FILE, parse_dates=["date"])
    pcr_dates = pd.DatetimeIndex(sorted(pcr["date"].dropna().unique()))
    pcr_sample_dates = pcr_dates[(pcr_dates >= SAMPLE_START) & (pcr_dates <= SAMPLE_END)]
    pcr_price_missing = sample_price.index.difference(pcr_dates)
    pcr_extra_vs_price = pcr_sample_dates.difference(sample_price.index)

    insample_days = len(sample_price.loc[INSAMPLE_START:INSAMPLE_END])
    outsample_days = len(sample_price.loc[OUTSAMPLE_START:OUTSAMPLE_END])

    rows = [
        {
            "檢查項目": "後續唯一價格資料源",
            "結果": "通過",
            "數量或日期": PRICE_FILE.name,
            "處理方式": "後續分析價格資料應改用此ratio日K；本檢查不修改既有策略腳本",
            "備註": "generated_at_taipei={}; source_sha256={}".format(
                metadata_value("generated_at_taipei"),
                metadata_value("source_sha256"),
            ),
        },
        {
            "檢查項目": "新ratio價格資料涵蓋",
            "結果": "通過" if len(sample_price) == 1956 else "需檢查",
            "數量或日期": "{}~{}；{}天".format(
                sample_price.index.min().date(),
                sample_price.index.max().date(),
                len(sample_price),
            ),
            "處理方式": "使用2018-06-05~2026-06-17共1956個完整交易日",
            "備註": "欄位={}".format(",".join(sample_price.columns)),
        },
        {
            "檢查項目": "與舊價格日曆差異",
            "結果": "新資料少1天",
            "數量或日期": "舊檔{}天；新檔{}天；舊有新無={}".format(
                len(old_price),
                len(sample_price),
                date_list(old_price.index.difference(sample_price.index)),
            ),
            "處理方式": "以新ratio價格日曆為準，缺少的價格交易日不補價",
            "備註": "缺少日為2021-10-24，舊檔該日Volume很低且新parquet無此交易日",
        },
        {
            "檢查項目": "三大法人資料日期對齊",
            "結果": "通過" if len(institutional_price_missing) == 0 else "需ffill",
            "數量或日期": "法人樣本日期{}天；價格日曆缺法人={}天；法人多於價格={}天".format(
                len(institutional_sample_dates),
                len(institutional_price_missing),
                len(institutional_extra_vs_price),
            ),
            "處理方式": (
                "依新價格交易日reindex；若價格日有法人缺值才ffill"
                if len(institutional_price_missing)
                else "可直接對齊新價格交易日，不需因2021-10-24補值"
            ),
            "備註": "各身份別：{}；法人多於價格日期={}".format(
                "; ".join(investor_status),
                date_list(institutional_extra_vs_price),
            ),
        },
        {
            "檢查項目": "PCR資料日期對齊",
            "結果": "通過" if len(pcr_price_missing) == 0 else "需ffill",
            "數量或日期": "PCR樣本日期{}天；價格日曆缺PCR={}天；PCR多於價格={}天".format(
                len(pcr_sample_dates),
                len(pcr_price_missing),
                len(pcr_extra_vs_price),
            ),
            "處理方式": (
                "依新價格交易日reindex；若價格日有PCR缺值才ffill"
                if len(pcr_price_missing)
                else "可直接對齊新價格交易日，不需因2021-10-24補值"
            ),
            "備註": "PCR多於價格日期={}".format(date_list(pcr_extra_vs_price)),
        },
        {
            "檢查項目": "2021-10-24處理方式",
            "結果": "排除",
            "數量或日期": "價格新檔={}, 舊價格={}, 法人={}, PCR={}".format(
                MISSING_SPECIAL_DATE in sample_price.index,
                MISSING_SPECIAL_DATE in old_price.index,
                MISSING_SPECIAL_DATE in institutional_dates,
                MISSING_SPECIAL_DATE in pcr_dates,
            ),
            "處理方式": "不補入新價格資料；法人/PCR亦不需要對此日做補值，因策略日曆以新價格資料為準",
            "備註": "這會讓2018-06-05~2026-06-17樣本從舊口徑1957天改為1956天",
        },
        {
            "檢查項目": "台積電800元分界點",
            "結果": "不需調整",
            "數量或日期": TSMC_800_DATE.date().isoformat(),
            "處理方式": "分界點來自台積電股票收盤價，不受台指期ratio價格資料替換影響",
            "備註": "In-sample結束仍為2024-04-08；Out-sample開始仍為2024-04-09",
        },
        {
            "檢查項目": "In-sample交易日數",
            "結果": "確認",
            "數量或日期": "{}~{}；{}天".format(
                INSAMPLE_START.date(), INSAMPLE_END.date(), insample_days
            ),
            "處理方式": "以新ratio價格日曆計算",
            "備註": "舊口徑1424天；因排除2021-10-24，新口徑為{}天".format(
                insample_days
            ),
        },
        {
            "檢查項目": "Out-sample交易日數",
            "結果": "確認",
            "數量或日期": "{}~{}；{}天".format(
                OUTSAMPLE_START.date(), OUTSAMPLE_END.date(), outsample_days
            ),
            "處理方式": "以新ratio價格日曆計算",
            "備註": "Out-sample不受2021-10-24影響",
        },
    ]

    output = pd.DataFrame(rows)
    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("\nratio主資料源整合檢查")
    print(output.to_string(index=False))
    print("\n已輸出：{}".format(OUTPUT_FILE.name))


if __name__ == "__main__":
    main()
