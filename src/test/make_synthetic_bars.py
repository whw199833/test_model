"""Generate synthetic 1-minute bars in the parquet format expected by megatron_ts/preprocessing.py.

Columns: Symbol, Date, Timestamp, Close, Volume (one file per month: YYYY-MM.parquet, so the
lexicographic file order == time order, as preprocessing.py requires).

The data has a little structure a model can learn, so the smoke test can tell "learns" from
"broken":
  * U-shaped intraday volatility and volume (learnable from the time-of-day embedding)
  * volatility clustering across days (learnable from recent |returns| / volume)
  * per-symbol AR(1) in minute returns (weak, learnable from the latest bars of a patch)
  * a common market factor with per-symbol beta
It is NOT market data; it only validates the pipeline and the training loop.

    python make_synthetic_bars.py --out D:/ffm_data/bars --symbols 50 --days 250
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MINUTES_AM = pd.timedelta_range("09:31:00", "11:30:00", freq="1min")
MINUTES_PM = pd.timedelta_range("13:01:00", "15:00:00", freq="1min")
DAY_OFFSETS = MINUTES_AM.append(MINUTES_PM)  # 240 bars/day (A-share-like session)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--symbols", type=int, default=50)
    p.add_argument("--days", type=int, default=250)
    p.add_argument("--start", default="2025-01-02")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    T = len(DAY_OFFSETS)
    dates = pd.bdate_range(a.start, periods=a.days)
    m = np.arange(T)
    u_shape = 1.0 + 1.5 * np.exp(-m / 20.0) + 0.8 * np.exp(-(T - 1 - m) / 20.0)

    # market factor (shared by all symbols)
    mkt_daily_vol = np.exp(np.cumsum(rng.normal(0, 0.15, a.days)) * 0.3)
    mkt = rng.standard_normal((a.days, T)) * u_shape * 4e-4 * mkt_daily_vol[:, None]

    frames = []
    for s in range(a.symbols):
        sym = f"SYN{s:03d}"
        beta = rng.uniform(0.5, 1.5)
        phi = rng.uniform(-0.08, 0.15)  # minute-return autocorrelation
        base_vol = rng.uniform(5e-4, 1.2e-3)
        vol_mu = rng.uniform(6.0, 9.0)
        # daily vol regime: log-AR(1)
        lv = np.zeros(a.days)
        for d in range(1, a.days):
            lv[d] = 0.9 * lv[d - 1] + rng.normal(0, 0.2)
        sig = base_vol * np.exp(lv)[:, None] * u_shape[None, :]          # (days, T)
        eps = rng.standard_normal((a.days, T))
        idio = np.empty_like(eps)
        idio[:, 0] = eps[:, 0] * sig[:, 0]
        for t in range(1, T):                                             # AR(1) within the day
            idio[:, t] = phi * idio[:, t - 1] * sig[:, t] / sig[:, t - 1] + eps[:, t] * sig[:, t]
        ret = beta * mkt + idio
        overnight = rng.normal(0, 3 * base_vol, a.days)
        ret[:, 0] += overnight
        logp = np.log(rng.uniform(10, 100)) + np.cumsum(ret.ravel())
        z = np.abs(ret) / sig
        volume = np.exp(vol_mu + 0.8 * np.log(u_shape)[None, :] + 0.5 * lv[:, None]
                        + 0.6 * z + rng.normal(0, 0.3, (a.days, T)))
        frames.append(pd.DataFrame({
            "Symbol": sym,
            "Date": np.repeat(dates.values, T),
            "Timestamp": (dates.values[:, None] + DAY_OFFSETS.values[None, :]).ravel(),
            "Close": np.round(np.exp(logp), 4),
            "Volume": np.round(volume.ravel()),
        }))

    df = pd.concat(frames, ignore_index=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("*.parquet"):
        old.unlink()
    for month, g in df.groupby(df["Date"].dt.strftime("%Y-%m")):
        g.to_parquet(a.out / f"{month}.parquet", index=False)
    print(f"wrote {len(df):,} bars, {a.symbols} symbols x {a.days} days x {T} bars/day -> {a.out}")


if __name__ == "__main__":
    main()
