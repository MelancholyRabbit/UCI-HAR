"""选题三的数据入口。所有路径相对于本文件，数据包直接读取，无需解压。"""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
FIG = OUT / "figures"
MODELS = OUT / "models"
for path in (DATA, TABLES, FIG, MODELS):
    path.mkdir(exist_ok=True, parents=True)

LABELS = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
CN = ["步行", "上楼", "下楼", "坐姿", "站立", "躺卧"]
IDS = np.arange(6)
SEED = 2026
KAGGLE_HASH = "431950be2adea269b54df9f2d93de29f46117f87fa5e3057c4ae36c4c00c78f4"


def save(name, table, index=False):
    table.to_csv(TABLES / f"{name}.csv", index=index, encoding="utf-8-sig")


def dump(name, obj):
    (OUT / f"{name}.json").write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_data():
    with ZipFile(DATA / "kaggle.zip") as z:
        tr, te = (pd.read_csv(z.open(f"{s}.csv")) for s in ("train", "test"))
    assert tr.columns.equals(te.columns)
    assert list(tr.columns[-2:]) == ["subject", "Activity"]
    assert tr.shape == (7352, 563) and te.shape == (2947, 563)
    assert set(tr.subject).isdisjoint(te.subject)
    assert tr.subject.nunique() == 21 and te.subject.nunique() == 9
    for frame in (tr, te):
        assert set(frame.Activity) == set(LABELS)
        assert np.isfinite(frame.iloc[:, :-1].values).all()
    return tr, te


def unpack(frame):
    x = frame.iloc[:, :-2].to_numpy(dtype=np.float64)
    y = pd.Categorical(frame.Activity, categories=LABELS).codes.astype(int)
    return x, y, frame.subject.to_numpy()


def metadata(names):
    """角度单列，2 个含陀螺仪与重力的角度不归入任何单传感器。"""
    catalog = pd.DataFrame({"feature": names})
    name = catalog.feature.str
    angle, time = name.startswith("angle"), name.startswith("t")
    gyro = name.contains("Gyro")
    catalog["domain"] = np.select([angle, time], ["angle", "time"], default="frequency")
    catalog["sensor"] = np.select([angle & gyro, gyro], ["cross", "gyro"], default="acc")
    assert (angle | time | name.startswith("f")).all()
    assert (angle | gyro | name.contains("Acc")).all()
    assert [time.sum(), name.startswith("f").sum(), angle.sum()] == [265, 289, 7]
    return catalog


def audit(tr, te, catalog):
    info = {"sha256": sha256((DATA / "kaggle.zip").read_bytes()).hexdigest()}
    counts = pd.DataFrame({"activity": LABELS, "name": CN})
    for split, frame in [("train", tr), ("test", te)]:
        x, _, s = unpack(frame)
        counts[split] = frame.Activity.value_counts().loc[LABELS].values
        info[split] = dict(windows=len(frame), subjects=np.unique(s).tolist(),
                           missing=int(frame.isna().sum().sum()), infinite=int(np.isinf(x).sum()),
                           duplicate_rows=int(frame.duplicated().sum()),
                           duplicate_x=int(frame.iloc[:, :-2].duplicated().sum()),
                           constant=int((np.ptp(x, axis=0) == 0).sum()),
                           minimum=float(x.min()), maximum=float(x.max()),
                           outside_range=int((np.abs(x) > 1.000001).sum()))
    full = pd.concat([tr, te], ignore_index=True)
    info["duplicate_x_all"] = int(full.iloc[:, :-2].duplicated().sum())
    counts["total"] = counts.train + counts.test
    counts["share"] = counts.total / len(full)
    save("distribution", counts)
    save("subject_counts", pd.crosstab(full.subject, full.Activity)[LABELS].assign(
        split=lambda a: np.where(a.index.isin(tr.subject), "train", "test")), True)
    save("feature_catalog", catalog)
    save("feature_counts", pd.crosstab(catalog.sensor, catalog.domain), True)
    dump("audit", info)
    return info
