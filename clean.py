import sys
import datetime as dt

import numpy as np
import pandas as pd

NUM_COLS = ["Depth", "HL", "TravelingBlockPosition", "ManifoldPressure", "ROP",
            "InletFlow", "Load", "BitPosition", "WedgePosition", "Turn_rotor"]


def restore_excel_dates(s: pd.Series) -> tuple[pd.Series, int]:
    is_date = s.map(lambda v: isinstance(v, (dt.datetime, pd.Timestamp)))
    num = pd.to_numeric(s.where(~is_date), errors="coerce").astype(float)
    ref = num.interpolate(limit_direction="both")
    for i in np.flatnonzero(is_date.values):
        d = s.iat[i]
        cands = [float(f"{d.year}.{d.month}"), float(f"{d.month}.{d.year}")]
        num.iat[i] = min(cands, key=lambda c: abs(c - ref.iat[i]))
    return num, int(is_date.sum())


def main(path: str) -> None:
    df = pd.read_excel(path)
    print("Исходный размер:", df.shape)

    for c in NUM_COLS:
        if df[c].dtype == object:
            df[c], n = restore_excel_dates(df[c])
            print(f"{c}: восстановлено {n} значений, испорченных Excel")
        df[c] = df[c].astype(float)

    df = df.sort_values("ID").reset_index(drop=True)
    dts = df["Time"].diff().dt.total_seconds()
    print("Шаг времени (с):", dts.value_counts().head(5).to_dict())
    print("Дубликаты времени:", int((dts == 0).sum()))
    for i in np.flatnonzero((dts <= 0).values):
        df.loc[i, "Time"] = df.loc[i - 1, "Time"] + pd.Timedelta(seconds=1)

    gap = df["Time"].diff().dt.total_seconds().fillna(0) > 300
    df["chunk"] = gap.cumsum()
    print("Разрывов записи > 5 мин:", int(gap.sum()))

    df["WedgePosition"] = (df["WedgePosition"] >= 0.85).astype(float)
    for c in ["ROP", "InletFlow", "Load", "ManifoldPressure"]:
        df[c] = df[c].clip(lower=0)
    df["BitPosition"] = df["BitPosition"].clip(lower=0)
    df["Turn_rotor"] = df["Turn_rotor"].clip(lower=0)

    df.to_parquet("clean.parquet")
    print("Сохранено clean.parquet:", df.shape)


if __name__ == "__main__":
    main(sys.argv[1])
