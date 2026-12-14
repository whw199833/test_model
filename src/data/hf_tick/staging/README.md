---
pretty_name: China Commodity & Financial Futures Tick Data (2011–2026)
language:
- zh
license: other
task_categories:
- time-series-forecasting
tags:
- finance
- futures
- tick-data
- market-microstructure
- china
size_categories:
- 100B<n<1T
---

# cn-futures-tick

Tick-level snapshots of all futures contracts listed on Chinese exchanges (SHFE, DCE, CZCE, CFFEX, INE, GFEX), **2011-01-04 → 2026-12-11**, as delivered by the data vendor: zipped CSVs, unmodified.

> Status: **raw** layer only. A cleaned / parquet layer (`processed/`) will be added later.

## Layout

```
raw/
├── monthly/YYYY/YYYYMM.zip          191 packs, 2011-01 … 2026-11 (~265 GB)
│     └── YYYYMM/YYYYMMDD/<contract>_<YYYYMMDD>.csv
└── daily/YYYYMM/YYYYMMDD.zip        135 packs (~22 GB), see "Daily packs" below
      └── <contract>_<YYYYMMDD>.csv
meta/
├── manifest.csv        one row per zip: path, bytes, n_csv, n_days, first_day, last_day
├── calendar.csv        every trading-day folder and the zip that contains it
├── products.csv        96 product codes with coverage (n_days, first/last day)
└── daily_dedup.csv     every vendor daily pack and why it was / wasn't uploaded
```

Each day folder holds one CSV per listed contract (e.g. `rb2605_20261102.csv`) plus vendor-built continuous series such as `rb主力连续` (dominant), `IF当月连续` / `下月连续` / `下季连续` / `隔季连续`. ~900–1000 files per day in recent years.

**Zip file names are GBK-encoded** (no UTF-8 flag). Python:

```python
import zipfile
z = zipfile.ZipFile("raw/monthly/2026/202611.zip")
name = lambda i: i.filename if i.flag_bits & 0x800 else i.filename.encode("cp437").decode("gbk")
files = [name(i) for i in z.infolist() if not i.is_dir()]
```

## CSV schema (15 columns, header row, UTF-8/ASCII content)

| column | meaning |
|---|---|
| `TradingDay` | date field as received from the exchange feed; **for night-session rows its meaning differs by exchange** (see notes) — use the folder date as the trading day |
| `InstrumentID` | contract code, e.g. `CF701` |
| `UpdateTime` | `HH:MM:SS` exchange time |
| `UpdateMillisec` | milliseconds (0 / 500 for 2 snapshots per second) |
| `LastPrice` | last traded price |
| `Volume` | **cumulative** traded volume of the day |
| `BidPrice1`, `BidVolume1` | best bid and size |
| `AskPrice1`, `AskVolume1` | best ask and size |
| `AveragePrice` | day VWAP as reported by the exchange (multiplier-scaled for some exchanges) |
| `Turnover` | **cumulative** turnover |
| `OpenInterest` | open interest |
| `UpperLimitPrice`, `LowerLimitPrice` | daily price limits |

Notes:
- Level-1 only (one bid / one ask level).
- Day folder / file suffix `YYYYMMDD` = **exchange trading day**; each file starts with the preceding night session (if the product trades at night). The `TradingDay` column of night rows is not consistent across exchanges: e.g. CZCE `CF701` in folder `20261102` (Mon) starts with `TradingDay=20261030` (calendar date of Friday night), while SHFE `au2508` in folder `20250703` starts with `TradingDay=20250703` (the trading day). To build timestamps, take the trading day from the folder and map night rows (`UpdateTime` ≥ 20:00 or ≤ 02:30) to the previous trading day's evening / following early morning.
- Pre-open / auction snapshots (e.g. 08:59, 20:59) and post-close snapshots are included; filter by session.
- Prices are sometimes written with float noise (`777.1400000000001`); round to the contract tick size.

## Daily packs

The vendor also ships a daily "after-close update" pack. For 2025-07 … 2026-11 these overlap the monthly packs:

| status in `meta/daily_dedup.csv` | count | uploaded? |
|---|---|---|
| `duplicate_of_monthly` — identical file names and sizes | 219 | no |
| `differs_from_monthly` — same rows numerically (float formatting differs), plus a few files present on only one side (e.g. extra `…F` contracts in daily, extra `主力连续` series in monthly on some days) | 126 | yes, under `raw/daily/` |
| `kept` — days not yet covered by a monthly pack (2026-12-01 … 12-11) | 9 | yes |
| incomplete download | 1 | no |

Prefer `raw/monthly` where both exist; use `raw/daily` for days after the last monthly pack.

## Intended use

Research on market microstructure and short-horizon forecasting (see the `financial_foundation_model` project of siesta-lab). Data originates from a commercial vendor; check the vendor's terms before redistribution or commercial use.
