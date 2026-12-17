"""用官方划分和训练集内按受试者分组的五折验证完成选题三建模实验。"""
import argparse
from collections import OrderedDict

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from har_data import (CN, IDS, LABELS, MODELS, SEED, audit, dump, metadata,
                      read_data, save, unpack)

MODEL_NAMES = OrderedDict(dummy="多数类基线", knn="K 近邻", logit="逻辑回归",
                          forest="随机森林", linear="线性 SVM", rbf="RBF SVM")
GROUP_NAMES = dict(acc_t="加速度·时域", acc_f="加速度·频域", gyro_t="陀螺仪·时域",
                   gyro_f="陀螺仪·频域", acc="加速度·时频", gyro="陀螺仪·时频",
                   time="双传感器·时域", freq="双传感器·频域", both="双传感器·时频",
                   acc_angle="加速度·时频及自身角度", angle="仅角度", rbf="全部特征",
                   top50="F 排名前 50", corr="相关性去冗余", corr50="去冗余后前 50",
                   corr100="去冗余后前 100", pca90="PCA 90%", pca95="PCA 95%", pca99="PCA 99%")
ALL = list(MODEL_NAMES) + [k for k in GROUP_NAMES if k != "rbf"]
METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
THRESHOLD = 0.95


def models():
    return dict(dummy=DummyClassifier(strategy="most_frequent"),
                knn=KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=1),
                logit=LogisticRegression(C=1.0, max_iter=3000, random_state=SEED),
                forest=RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                              random_state=SEED, n_jobs=2),
                linear=SVC(kernel="linear", C=0.1, cache_size=400),
                rbf=SVC(kernel="rbf", C=10.0, gamma="scale", cache_size=400))


def select(x, y):
    """按训练折的单因素方差分析 F 值由高到低，贪心去掉与已选列高度相关的列。"""
    scores = f_classif(x, y)[0]
    order = np.argsort(-scores, kind="stable")
    r = np.corrcoef(x, rowvar=False)
    kept, removed_by = [], {}
    for j in order:
        if kept:
            prev = kept[np.argmax(np.abs(r[j, kept]))]
            if abs(r[j, prev]) >= THRESHOLD:
                removed_by[j] = prev
                continue
        kept.append(j)
    return scores, order, r, np.array(kept), removed_by


def feature_groups(catalog):
    t = (catalog.domain == "time").to_numpy()
    f = (catalog.domain == "frequency").to_numpy()
    a = (catalog.sensor == "acc").to_numpy()
    g = (catalog.sensor == "gyro").to_numpy()
    return dict(acc_t=a & t, acc_f=a & f, gyro_t=g & t, gyro_f=g & f,
                acc=a & (t | f), gyro=g & (t | f), time=t, freq=f, both=t | f,
                acc_angle=a, angle=~(t | f))


def feature_analysis(x, z, y, catalog, selection, pca, projected, importance):
    scores, order, r, kept, removed = selection
    names = catalog.feature.to_numpy()
    ranks = catalog.copy()
    ranks["F"] = scores
    ranks["rank"] = np.argsort(order) + 1
    ranks["forest_mdi"] = importance
    ranks["kept_rank"] = pd.Series(np.arange(1, len(kept)+1), index=kept, dtype="Int64")
    ranks["removed_by"] = [names[removed[j]] if j in removed else "" for j in range(len(names))]
    save("selection", ranks.sort_values("rank"))
    save("correlation", pd.DataFrame(r, index=names, columns=names), True)
    i, j = np.triu_indices(len(names), k=1)
    pairs = pd.DataFrame(dict(first=names[i], second=names[j], r=r[i, j], abs_r=np.abs(r[i, j])))
    strong = pairs[pairs.abs_r >= THRESHOLD].sort_values("abs_r", ascending=False)
    save("high_correlations", strong)
    sensors = catalog.sensor.to_numpy()
    cross = ((sensors[i] == "acc") & (sensors[j] == "gyro")) | (
             (sensors[i] == "gyro") & (sensors[j] == "acc"))
    save("cross_sensor_top", pairs[cross].nlargest(30, "abs_r"))
    cum = np.cumsum(pca.explained_variance_ratio_)
    save("pca_variance", pd.DataFrame(dict(pc=np.arange(1, len(names)+1),
                                          ratio=pca.explained_variance_ratio_, cumulative=cum)))
    save("pca_loadings", pd.DataFrame(pca.components_[:5].T, index=names,
                                      columns=[f"PC{k}" for k in range(1, 6)]), True)
    save("train_projection", pd.DataFrame(dict(PC1=projected[:, 0], PC2=projected[:, 1],
                                                activity=np.array(LABELS)[y])))
    stats = []
    for code in IDS:
        v = x[y == code]
        frame = catalog.copy()
        frame["activity"] = LABELS[code]
        frame["mean"], frame["std"] = v.mean(0), v.std(0, ddof=1)
        frame["q25"], frame["median"], frame["q75"] = np.quantile(v, [.25, .5, .75], axis=0)
        frame["mean_z"] = z[y == code].mean(0)
        stats.append(frame)
    save("feature_statistics", pd.concat(stats))
    dump("analysis", dict(strong_pairs=len(strong), all_pairs=len(pairs), cross_pairs=int(cross.sum()),
                          strong_cross_pairs=int((cross & (pairs.abs_r.values >= THRESHOLD)).sum()),
                          selected=len(kept), selected_max_corr=float(np.abs(
                              r[np.ix_(kept, kept)] - np.eye(len(kept))).max()),
                          pca_dims={str(k): int(np.searchsorted(cum, k / 100)+1)
                                    for k in [80, 90, 95, 99]}))


def fit_fold(fold, fit_idx, val_idx, x, y, xt, catalog):
    is_test = fold == 0
    scaler = StandardScaler()
    z = scaler.fit_transform(x[fit_idx])
    v = scaler.transform(xt if is_test else x[val_idx])
    train_y = y[fit_idx]
    predictions, dims = {}, {}
    for key, model in models().items():
        model.fit(z, train_y)
        predictions[key], dims[key] = model.predict(v), z.shape[1]
        if is_test and key == "forest":
            importance = model.feature_importances_
        if is_test and key != "dummy":
            joblib.dump({"features": catalog.feature.tolist(), "labels": LABELS,
                         "scaler": scaler, "model": model}, MODELS / f"{key}.joblib", compress=3)
    print(f"fold {fold}: classifiers complete", flush=True)

    def compare(key, a, b):
        fitted = models()["rbf"].fit(a, train_y)
        predictions[key], dims[key] = fitted.predict(b), a.shape[1]

    groups = feature_groups(catalog)
    selection = select(z, train_y)
    _, order, _, kept, _ = selection
    groups.update(top50=order[:50], corr=kept, corr50=kept[:50], corr100=kept[:100])
    for key, idx in groups.items():
        compare(key, z[:, idx], v[:, idx])
    pca = PCA(svd_solver="full")
    a, b = pca.fit_transform(z), pca.transform(v)
    for k in (90, 95, 99):
        d = np.searchsorted(np.cumsum(pca.explained_variance_ratio_), k / 100) + 1
        compare(f"pca{k}", a[:, :d], b[:, :d])
    if is_test:
        feature_analysis(x, z, train_y, catalog, selection, pca, a, importance)
        save("standardization", catalog.assign(mean=scaler.mean_, scale=scaler.scale_))
    print(f"fold {fold}: {len(predictions)} configurations complete", flush=True)
    assert set(predictions) == set(ALL)
    return predictions, dims


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=IDS, average="macro", zero_division=0)
    return dict(zip(METRICS, [accuracy_score(y, pred), p, r, f]))


def evaluate(y, s, preds, fold, dims):
    rows = []
    for key in ALL:
        rows.append(dict(fold=fold, key=key, n_subjects=len(set(s)), n=len(y),
                         dimensions=dims[key], **metrics(y, preds[key])))
    return rows


def details(y, s, preds, split, folds):
    labels = np.array(LABELS)
    records = pd.DataFrame(dict(row=np.arange(1, len(y)+1), subject=s, fold=folds, actual=labels[y]))
    classes, matrices, individuals, errors = [], [], [], []
    for key in ALL:
        pred = preds[key]
        records[key] = labels[pred]
        p, r, f, n = precision_recall_fscore_support(y, pred, labels=IDS, zero_division=0)
        for i in IDS:
            classes.append(dict(key=key, activity=LABELS[i], name=CN[i], precision=p[i],
                                recall=r[i], f1=f[i], support=n[i]))
        cm = confusion_matrix(y, pred, labels=IDS)
        matrices.append(pd.DataFrame(cm, columns=LABELS).assign(key=key, actual=LABELS))
        for i, j in zip(*np.triu_indices(6, k=1)):
            errors.append(dict(key=key, a=CN[i], b=CN[j], a_to_b=cm[i, j], b_to_a=cm[j, i],
                               total=cm[i, j]+cm[j, i]))
        for subject in np.unique(s):
            m = s == subject
            individuals.append(dict(key=key, subject=subject, n=int(m.sum()),
                                    errors=int((y[m] != pred[m]).sum()), **metrics(y[m], pred[m])))
    save(f"{split}_predictions", records)
    save(f"{split}_classes", pd.DataFrame(classes))
    save(f"{split}_confusion", pd.concat(matrices)[["key", "actual"] + LABELS])
    save(f"{split}_subjects", pd.DataFrame(individuals))
    save(f"{split}_errors", pd.DataFrame(errors).sort_values(["key", "total"], ascending=[True, False]))


def bootstrap(y, s, preds):
    """以受试者为整簇重采样，各方案共用同一组抽样下标。"""
    subjects = np.unique(s)
    n = len(subjects)
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=5000)
    acc, macro = {}, {}
    for key, pred in preds.items():
        by_id = np.array([confusion_matrix(y[s == i], pred[s == i], labels=IDS) for i in subjects])
        cm = np.einsum("bs,sij->bij", draws, by_id)
        tp = cm.diagonal(axis1=1, axis2=2)
        acc[key] = tp.sum(1) / cm.sum((1, 2))
        macro[key] = (2*tp / (cm.sum(1) + cm.sum(2))).mean(1)
    def bounds(a, prefix):
        lo, hi = np.quantile(a, [.025, .975])
        return {prefix+"_lo": lo, prefix+"_hi": hi}
    save("test_intervals", pd.DataFrame([dict(key=k, **bounds(acc[k], "accuracy"),
                                               **bounds(macro[k], "f1")) for k in ALL]))
    comparisons = [("both","acc"), ("both","gyro"), ("both","time"), ("both","freq"),
                   ("rbf","both"), ("rbf","acc_angle"), ("rbf","pca95"), ("rbf","corr100"),
                   ("rbf","linear"), ("rbf","logit"), ("rbf","forest"), ("rbf","knn"),
                   ("linear","logit"), ("corr","rbf"), ("corr50","top50")]
    rows = []
    for a, b in comparisons:
        ma, mb = metrics(y, preds[a]), metrics(y, preds[b])
        rows.append(dict(a=a, b=b, accuracy_delta=ma["accuracy"]-mb["accuracy"],
                         f1_delta=ma["f1_macro"]-mb["f1_macro"],
                         **bounds(acc[a]-acc[b], "accuracy"), **bounds(macro[a]-macro[b], "f1")))
    save("paired_differences", pd.DataFrame(rows))


def run(jobs):
    tr, te = read_data()
    catalog = metadata(tr.columns[:-2])
    audit(tr, te, catalog)
    x, y, s = unpack(tr)
    xt, yt, st = unpack(te)
    splits = list(GroupKFold(n_splits=5).split(x, y, s))
    oof = {key: np.full(len(y), -1) for key in ALL}
    folds = np.zeros(len(y), dtype=int)
    fold_scores, subject_splits = [], []
    for fold, (a, b) in enumerate(splits, 1):
        assert set(s[a]).isdisjoint(s[b]) and set(y[b]) == set(IDS)
        folds[b] = fold
        subject_splits.append(dict(fold=fold, train=np.unique(s[a]).tolist(),
                                   validation=np.unique(s[b]).tolist()))
    dump("folds", subject_splits)
    cv = joblib.Parallel(n_jobs=jobs, prefer="threads")(
        joblib.delayed(fit_fold)(fold, a, b, x, y, xt, catalog)
        for fold, (a, b) in enumerate(splits, 1))
    for fold, ((_, b), (preds, dims)) in enumerate(zip(splits, cv), 1):
        for key in ALL:
            oof[key][b] = preds[key]
            assert len(preds[key]) == len(b)
        fold_scores.extend(evaluate(y[b], s[b], preds, fold, dims))
    assert all((v >= 0).all() for v in oof.values())
    details(y, s, oof, "oof", folds)
    fold_scores = pd.DataFrame(fold_scores)
    save("fold_scores", fold_scores)
    group = fold_scores.groupby("key")[METRICS]
    summary = group.mean().add_prefix("cv_").join(group.std().add_prefix("sd_"))
    best = summary.loc[list(MODEL_NAMES), "cv_f1_macro"].idxmax()
    dump("choice", {"criterion": "max mean macro F1 over five GroupKFold splits, full features",
                    "model": best, "seed": SEED, "cv_f1": summary.loc[best, "cv_f1_macro"]})
    print("Selected by validation:", best, flush=True)
    # 完成选模后才评估官方测试集。对照实验均提前指定，测试结果不反馈到训练。
    pred, dims = fit_fold(0, np.arange(len(y)), None, x, y, xt, catalog)
    details(yt, st, pred, "test", np.zeros(len(yt), dtype=int))
    test = pd.DataFrame(evaluate(yt, st, pred, 0, dims)).set_index("key")
    combined = test[["dimensions"] + METRICS].join(summary)
    for name, mapping in [("models", MODEL_NAMES), ("ablations", GROUP_NAMES)]:
        table = combined.loc[list(mapping)].copy()
        table.insert(0, "name", list(mapping.values()))
        save(name, table, True)
    bootstrap(yt, st, pred)
    print(combined[["dimensions","cv_f1_macro","sd_f1_macro","accuracy","f1_macro"]].round(5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=3, choices=range(1, 6), help="并行验证折数")
    with threadpool_limits(limits=1):
        run(parser.parse_args().jobs)
