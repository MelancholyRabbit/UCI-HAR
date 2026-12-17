"""根据特征原表、预测和持久化模型独立复算结果。"""
import json
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

from experiment import ALL, MODEL_NAMES, METRICS, feature_groups
from har_data import (IDS, LABELS, DATA, MODELS, OUT, TABLES, KAGGLE_HASH, metadata,
                      read_data, unpack, dump)


def table(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def recompute(y, p):
    report = classification_report(y, p, labels=LABELS, output_dict=True, zero_division=0)
    avg = report["macro avg"]
    return [report["accuracy"], avg["precision"], avg["recall"], avg["f1-score"]]


def main():
    tr, te = read_data()
    assert sha256((DATA/"kaggle.zip").read_bytes()).hexdigest() == KAGGLE_HASH
    source = json.loads((OUT/"source_check.json").read_text())
    assert sha256((DATA/"uci.zip").read_bytes()).hexdigest() == source["sha256"]
    assert max(source[s]["max_abs_diff"] for s in ("train", "test")) <= 1e-6
    groups = feature_groups(metadata(tr.columns[:-2]))
    for a, b in [("acc", "gyro"), ("time", "freq")]:
        assert np.array_equal(groups[a] | groups[b], groups["both"])
        assert not (groups[a] & groups[b]).any()
    scores = pd.concat([table("models"),table("ablations")]).drop_duplicates("key").set_index("key")
    assert set(scores.index) == set(ALL)
    cv = table("fold_scores").set_index(["fold", "key"])
    assert cv.shape[0] == 5 * len(ALL)
    for split, frame in [("oof",tr), ("test",te)]:
        p = table(split+"_predictions")
        cm = table(split+"_confusion")
        assert (p.subject == frame.subject).all() and (p.actual == frame.Activity).all()
        assert (p.row == frame.index+1).all() and p.groupby("subject").fold.nunique().max()==1
        for k in ALL:
            assert set(p[k]) <= set(LABELS)
            counts = cm[cm.key==k].set_index("actual").loc[LABELS,LABELS].to_numpy()
            np.testing.assert_array_equal(counts,confusion_matrix(p.actual,p[k],labels=LABELS))
            if split=="oof":
                folds = []
                for f in range(1,6):
                    part = p[p.fold==f]
                    folds.append(recompute(part.actual,part[k]))
                    np.testing.assert_allclose(folds[-1],cv.loc[(f,k),METRICS],atol=1e-10)
                np.testing.assert_allclose(np.mean(folds,axis=0),
                    scores.loc[k,["cv_"+m for m in METRICS]].astype(float),atol=1e-10)
            else:
                np.testing.assert_allclose(recompute(p.actual,p[k]),scores.loc[k,METRICS].astype(float),atol=1e-10)
    x, _, _ = unpack(tr)
    xt, _, _ = unpack(te)
    for k in MODEL_NAMES:
        if k == "dummy":
            continue
        model = joblib.load(MODELS / (k+".joblib"))
        assert model["features"] == list(te.columns[:-2]) and model["labels"] == LABELS
        np.testing.assert_allclose(model["scaler"].mean_, x.mean(0),atol=1e-10)
        pred = model["model"].predict(model["scaler"].transform(xt))
        np.testing.assert_array_equal(np.array(LABELS)[pred],p[k])
    sel = table("selection").dropna(subset=["kept_rank"]).feature
    assert np.abs(np.corrcoef(tr[sel].to_numpy(),rowvar=False)-np.eye(len(sel))).max() < 0.95
    pca = table("pca_variance").cumulative.values
    for k in [90,95,99]:
        assert np.searchsorted(pca,k/100)+1 == scores.loc[f"pca{k}","dimensions"]
    assert len(table("signal_windows")) == len(tr)
    for k in ["body_acc", "body_gyro"]:
        bands = table("signal_windows").filter(regex=k+"_.*Hz$")
        np.testing.assert_allclose(bands.sum(axis=1),1.0)
    choice = json.loads((OUT/"choice.json").read_text())
    assert scores.loc[list(MODEL_NAMES),"cv_f1_macro"].idxmax()==choice["model"]
    checks = dict(status="passed", folds=5, configurations=len(ALL), cv_scores=len(cv),
                  confusion_matrices=len(ALL)*2, saved_models=len(MODEL_NAMES)-1,
                  test_rows=len(te), train_rows=len(tr), selected=choice["model"])
    dump("verification",checks)
    print(checks)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
