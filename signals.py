"""核对 UCI 与 Kaggle 的行序，再使用官方训练集的惯性窗口计算物理量和频谱。"""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import periodogram

from har_data import DATA, IDS, LABELS, CN, dump, read_data, save, unpack

FS, WIDTH = 50, 128
SENSORS = ["body_acc", "body_gyro"]


def load_signals():
    tr, te = read_data()
    path = DATA / "uci.zip"
    match = {"sha256": sha256(path.read_bytes()).hexdigest()}
    with ZipFile(path) as outer, ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        def txt(name):
            with z.open("UCI HAR Dataset/" + name + ".txt") as f:
                return np.loadtxt(f)
        mapping = z.read("UCI HAR Dataset/activity_labels.txt").decode().splitlines()
        assert [line.split()[1] for line in mapping if line.strip()] == LABELS
        for split, frame in [("train", tr), ("test", te)]:
            x, y, s = unpack(frame)
            assert np.array_equal(txt(f"{split}/subject_{split}"), s)
            assert np.array_equal(txt(f"{split}/y_{split}"), y + 1)
            raw = txt(f"{split}/X_{split}")
            err = np.abs(raw - x)
            match[split] = dict(rows=len(y), subject_match=True, label_match=True,
                                max_abs_diff=float(err.max()), entries=int(x.size))
            np.testing.assert_allclose(x, raw, atol=1e-6, rtol=0)
        signals = {}
        for sensor in SENSORS:
            signals[sensor] = np.stack(
                [txt(f"train/Inertial Signals/{sensor}_{a}_train") for a in "xyz"], axis=1)
            assert signals[sensor].shape == (len(tr), 3, WIDTH)
            assert np.isfinite(signals[sensor]).all()
    dump("source_check", match)
    print(match)
    return tr, signals


def main():
    tr, signals = load_signals()
    _, y, subjects = unpack(tr)
    windows = pd.DataFrame(dict(row=np.arange(1, len(y)+1), subject=subjects, activity=tr.Activity))
    spectra, summaries, examples = [], [], []
    for sensor, data in signals.items():
        rms = np.sqrt((data**2).sum(axis=1).mean(axis=1))
        windows[sensor + "_rms"] = rms
        # 每轴去均值，周期 Hann 窗、单边功率谱密度，三轴相加。直流项不参与主频和频带统计。
        freq, psd = periodogram(data, fs=FS, window="hann", detrend="constant", axis=-1,
                                scaling="density")
        psd = psd.sum(axis=1)
        peak = freq[1:][np.argmax(psd[:, 1:], axis=1)]
        windows[sensor + "_peak_hz"] = peak
        for lo, hi in [(0, 3), (3, 8), (8, 25)]:
            frac = psd[:, (freq > lo) & (freq <= hi)].sum(1) / psd[:, 1:].sum(1)
            windows[f"{sensor}_{lo}_{hi}Hz"] = frac
        for c in IDS:
            m = y == c
            q = np.quantile(psd[m], [.25, .5, .75], axis=0)
            spectra.append(pd.DataFrame(dict(activity=LABELS[c], sensor=sensor, hz=freq,
                                              q25=q[0], median=q[1], q75=q[2])))
            row = dict(activity=LABELS[c], name=CN[c], sensor=sensor, n=int(m.sum()))
            for col in windows.filter(regex=f"^{sensor}_").columns:
                key = col[len(sensor)+1:]
                for suffix, val in zip(["q25", "median", "q75"], np.quantile(windows.loc[m, col], [.25,.5,.75])):
                    row[f"{key}_{suffix}"] = val
            summaries.append(row)
    for c in IDS:
        # 在两传感器 RMS 的对数空间中选择距类别中位数最近的单个真实窗口。
        ids = np.flatnonzero(y == c)
        log_rms = np.log(windows.loc[ids, [k+"_rms" for k in SENSORS]].to_numpy())
        i = ids[np.linalg.norm(log_rms - np.median(log_rms, axis=0), axis=1).argmin()]
        example = pd.DataFrame(dict(seconds=np.arange(WIDTH)/FS, subject=subjects[i],
                                    row=i+1, activity=LABELS[c]))
        for k, signal in signals.items():
            for d, axis in enumerate("xyz"):
                example[k+"_"+axis] = signal[i, d]
        examples.append(example)
    save("waveforms", pd.concat(examples))
    save("spectra", pd.concat(spectra))
    save("signal_windows", windows)
    stats = pd.DataFrame(summaries)
    save("signal_summary", stats)
    print(stats[["name","sensor","rms_median","peak_hz_median","0_3Hz_median"]])


if __name__ == "__main__":
    main()
