"""对与 Kaggle 相同格式的 CSV 预测。输入可不含 subject 和 Activity。"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from har_data import MODELS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("csv",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--model",choices=["logit","linear","rbf","knn","forest"],default="logit")
    args=parser.parse_args()
    if args.output.exists():
        parser.error("输出路径已存在，请指定新文件。")
    bundle=joblib.load(MODELS / f"{args.model}.joblib")
    frame=pd.read_csv(args.csv)
    required=bundle["features"]
    missing=set(required)-set(frame.columns)
    if missing:
        parser.error(f"缺少 {len(missing)} 个特征，例如 {sorted(missing)[:3]}")
    x=frame[required].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        parser.error("输入特征含有缺失值或无穷值。")
    pred=bundle["model"].predict(bundle["scaler"].transform(x))
    out=frame[[c for c in ["subject","Activity"] if c in frame]].copy()
    out.insert(0,"row",np.arange(1,len(frame)+1))
    out["prediction"]=np.array(bundle["labels"])[pred]
    out.to_csv(args.output,encoding="utf-8-sig",index=False)


if __name__=="__main__":
    main()
