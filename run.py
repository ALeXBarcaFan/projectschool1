import subprocess
import sys

import numpy as np
import pandas as pd

from cluster import K, prepare, fit_kmeans, smooth, internal_metrics, segments_stats
from features import build

NAMES = {
    "drill_rot": "Бурение с вращением",
    "drill_slide": "Бурение без вращения",
    "reaming": "Проработка и промывка",
    "trip_in": "СПО: спуск",
    "trip_out": "СПО: подъём",
    "slips": "Наращивание на клиньях",
    "hang": "Ожидание на весу без промывки",
    "surface_work": "Работы с пустым крюком (КНБК)",
    "surface_idle": "Простой у устья",
}
ORDER = list(NAMES)


def name_clusters(prof: pd.DataFrame) -> dict:
    p = prof.copy(); out = {}
    def take(key, idx):
        out[idx] = key; p.drop(index=idx, inplace=True)
    two = p["drill_rate"].nlargest(2).index
    rot = p.loc[two, "rotor"].idxmax()
    take("drill_rot", rot)
    take("drill_slide", [i for i in two if i != rot][0])
    take("trip_in", p["trip_rate"].idxmax())
    take("trip_out", p["trip_rate"].idxmin())
    surf = p[p["bit_height"] > 2000]
    take("surface_work", surf["block_speed"].idxmax())
    take("surface_idle", p[p["bit_height"] > 2000].index[0])
    take("reaming", p["flow"].idxmax())
    take("slips", p["slips_open"].idxmin())
    take("hang", p.index[0])
    return out


def main(path):
    subprocess.run([sys.executable, "clean.py", path], check=True)
    df = pd.read_parquet("clean.parquet")
    feat = build(df)
    X, cols = prepare(feat)

    km = fit_kmeans(X)
    raw = km.labels_
    lab = smooth(raw, df["Time"], win="60s", min_sec=120)

    prof = feat.assign(bit_height=df["BitPosition"], drill_rate=feat["drill_rate"] * 60,
                       cls=lab).groupby("cls").median()
    mapping = name_clusters(prof)
    key = pd.Series(lab).map(mapping)
    label = key.map({k: i + 1 for i, k in enumerate(ORDER)}).astype(int)

    sub = pd.DataFrame({"ID": df["ID"], "label": label})
    assert sub["label"].nunique() == K and len(sub) == len(df)
    sub.to_csv("submission.csv", index=False)

    sil, db = internal_metrics(X, lab); nseg, md = segments_stats(lab, df["Time"])
    print(f"Silhouette={sil:.3f}  Davies-Bouldin={db:.3f}  сегментов={nseg}  медиана={md:.0f} c")

    desc = prof.rename(index=mapping).loc[ORDER]
    desc.insert(0, "label", range(1, K + 1)); desc.insert(1, "name", [NAMES[k] for k in ORDER])
    dt = df["Time"].diff().dt.total_seconds().fillna(0)
    dt = dt.where(dt <= 300, 0)
    desc["hours"] = (dt.groupby(label.values).sum().sort_index() / 3600).values.round(1)
    desc["share_%"] = (desc["hours"] / desc["hours"].sum() * 100).round(1)
    desc.round(2).to_csv("classes.csv", encoding="utf-8-sig")
    print(desc[["label", "name", "hours"]].to_string())
    pd.DataFrame({"raw": raw, "label": label}).to_parquet("final_labels.parquet")


if __name__ == "__main__":
    main(sys.argv[1])
