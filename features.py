import numpy as np
import pandas as pd


def roll(s: pd.Series, win: str, fn: str = "mean") -> pd.Series:
    return getattr(s.rolling(win, center=True, min_periods=1), fn)()


def chunk_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.set_index("Time")
    f = pd.DataFrame(index=g.index)
    bit_depth = g["Depth"] - g["BitPosition"]
    t_min = (g.index - g.index[0]).total_seconds() / 60

    def rate(s, win):
        half = pd.Timedelta(win).total_seconds() / 120
        t = np.asarray(t_min, dtype=float)
        lo = np.clip(t - half, t[0], t[-1]); hi = np.clip(t + half, t[0], t[-1])
        v = s.to_numpy(dtype=float)
        span = hi - lo
        r = (np.interp(hi, t, v) - np.interp(lo, t, v)) / np.where(span > 0, span, np.nan)
        return pd.Series(r, index=s.index)

    f["off_bottom"] = np.log1p(g["BitPosition"])
    f["bit_depth"] = np.log1p(bit_depth.clip(lower=0))
    f["drill_rate"] = rate(g["Depth"], "10min").clip(lower=0).fillna(0)
    f["trip_rate"] = rate(bit_depth, "15min").fillna(0)
    f["flow"] = roll(g["InletFlow"], "2min")
    f["pressure"] = roll(g["ManifoldPressure"], "2min")
    f["rotor"] = roll(g["Turn_rotor"].clip(lower=0), "2min")
    f["slips_open"] = roll(g["WedgePosition"], "5min")
    f["block_std"] = roll(g["TravelingBlockPosition"], "5min", "std").fillna(0)
    dt = g.index.to_series().diff().dt.total_seconds().clip(1, 10).fillna(5)
    speed = (g["TravelingBlockPosition"].diff().abs() / dt * 60).fillna(0).clip(upper=60)
    f["block_speed"] = roll(speed, "2min")
    f["hookload"] = roll(g["HL"], "2min")
    f["hook_empty"] = roll((g["HL"] < 20).astype(float), "2min")
    f["load"] = roll(g["Load"], "2min")
    return f.reset_index(drop=True)


def build(df: pd.DataFrame) -> pd.DataFrame:
    parts = [chunk_features(g) for _, g in df.groupby("chunk", sort=True)]
    feat = pd.concat(parts, ignore_index=True)
    feat.index = df.index
    return feat


if __name__ == "__main__":
    df = pd.read_parquet("clean.parquet")
    feat = build(df)
    feat.to_parquet("features.parquet")
    print(feat.describe().T.round(3).to_string())
