# 智能手机多传感器人体活动识别与行为特征分析

采用 UCI HAR 数据集，比较五种分类器和不同传感器特征的识别效果。查看 [模型对比](outputs/tables/models.csv)、[特征组合对比](outputs/tables/ablations.csv) 和 [全部模型混淆矩阵](outputs/figures/12_all_confusions.png)。

## 本次运行结果

采用原始划分，训练集包含 21 人、7,352 个窗口，测试集包含另外 9 人、2,947 个窗口。所有模型输入均排除受试者编号。训练集内部按人做五折交叉验证，每折独立拟合预处理和分类器。

| 全特征分类器 | 验证宏 F1 | 测试准确率 | 测试宏精确率 | 测试宏召回率 | 测试宏 F1 |
|---|---:|---:|---:|---:|---:|
| 多数类基线 | 5.35% | 18.22% | 3.04% | 16.67% | 5.14% |
| K 近邻 | 86.95% | 88.90% | 89.81% | 88.39% | 88.59% |
| 随机森林 | 91.65% | 92.57% | 92.64% | 92.27% | 92.37% |
| RBF SVM | 92.28% | 95.49% | 95.59% | 95.31% | 95.40% |
| 线性 SVM | 93.11% | **96.17%** | 96.34% | 96.07% | **96.15%** |
| 逻辑回归 | **93.40%** | 95.55% | 95.84% | 95.42% | 95.53% |

- **模型选择**依据训练集五折平均宏 F1。最终选出的逻辑回归在独立测试集有 131 个错误，其中 58 个是坐姿误判为站立，13 个是站立误判为坐姿。线性 SVM 测试准确率最高，两者配对差值的受试者重采样区间包含零。
- **传感器对照**统一使用 RBF SVM，单用加速度、单用角速度及二者融合的时频特征分别得到 91.35%、80.18% 和 95.55% 准确率。三组均剔除 7 个角度特征。只用双传感器的 265 个时域特征得到 95.66%。
- **降维**按 F 值排序并用 |r| ≥ 0.95 去冗余后保留 287 列，准确率为 95.96%。PCA 保留 95% 方差需要 102 维，准确率为 94.13%。

## 复现实验

推荐 Python 3.11，CPU 即可。进入项目根目录，在独立 Python 环境中运行以下命令。

```bash
python -m pip install -r requirements.txt
python run_all.py --jobs 3
python paper/evidence.py
```

本次在该工作区执行 `python run_all.py --jobs 5`。参数从 1 至 5 控制同时计算的验证折数，内存受限时设为 1。入口会覆盖 `outputs/` 中同名的实验输出。项目内已准备好数据和字体时无需重新下载。若只复制源码，首次运行从公开源下载并检查 SHA-256。若数据源更新，需核查版本并确认文件内容后再更新校验值。

| 实验与步骤 | 执行脚本 | 核心输出 |
|---|---|---|
| 下载与校验 | `prepare.py` | `data/kaggle.zip`、`data/uci.zip`、中文字体 |
| 数据读取与清洗检查 | `har_data.py`，由主实验调用 | `audit.json`、`distribution.csv`、`feature_catalog.csv` |
| 核对数据源，分析时域与频域 | `signals.py` | `source_check.json`、`signal_summary.csv`、`spectra.csv`、`waveforms.csv` |
| 相关性、方差分析、PCA | `experiment.py` | `selection.csv`、`correlation.csv`、`pca_variance.csv` |
| 分类、评估与传感器消融 | `experiment.py` | `models.csv`、`ablations.csv`、`fold_scores.csv`、`models/*.joblib` |
| 特征贡献和误差分析 | `experiment.py` | `test_errors.csv`、`test_subjects.csv`、`paired_differences.csv` |
| 独立复算 | `verify.py` | `verification.json` |
| 绘图与文档 | `figures.py`、`report.py` | `figures/*.png`、`选题三-实验报告.pdf` 与 `.docx` |

JSON 在 `outputs/` 下。CSV 在 `outputs/tables/` 下，采用 UTF-8 BOM 编码。单独运行 `python verify.py` 能从已保存的预测复算 120 行验证指标、24 组测试结果与 48 个混淆矩阵，并核对保存的五个分类器。报告正文基于本次实验撰写，图表按 CSV 生成，修改数据或模型后需同步复核正文与结论。

运行 `paper/evidence.py` 可根据同一窗口在两个方案中的预测结果复算[逐类变化](paper/补充分析/paired_by_class.csv)和[逐人变化](paper/补充分析/paired_by_subject.csv)。原始数据包和模型权重由运行脚本下载或训练生成。

### 读取结果

- `models.csv` 与 `ablations.csv` 的 `rbf` 行共用同一份结果，共计 24 组不同配置。无前缀为独立测试指标，`cv_` 为分组五折等权均值，`sd_` 为五折样本标准差。CSV 中指标为 0 至 1 的小数，配对差乘 100 得百分点。
- `oof_*` 是每名训练受试者在其验证折的预测与汇总，`test_*` 是官方测试集记录。预测表的 `row` 从 1 开始，不含文件标题。矩阵行为真实活动，列为预测活动。
- `feature_statistics.csv` 提供每种活动下 561 个原始特征的描述统计及标准分数均值。`selection.csv` 中 `rank` 为 F 值排序，`kept_rank` 非空表示去冗余后保留，`removed_by` 为被过滤列对应的保留特征，`forest_mdi` 为随机森林不纯度重要性。
- `acc_t`、`acc_f`、`gyro_t`、`gyro_f` 分别表示两种传感器的时域与频域子集。`both` 是这四组的并集。`acc_angle` 在加速度组加入五个单源角度，`angle` 单用全部七个角度。`corr50` 和 `corr100` 分别在已去冗余列中取前 50 和 100 项。
- `test_intervals.csv` 及 `paired_differences.csv` 以 9 名测试受试者为簇，有放回重采样 5,000 次，给出 95% 分位数区间。差值方向为 a 减 b，结果仅供描述这批受试者上的不确定性。

### 使用已训练模型

对具备相同 561 个列名和特征定义的 CSV 可直接预测。可附带 `subject`、`Activity`，列顺序不限。默认使用验证选出的逻辑回归，无法直接输入手机原始波形。只从可信本地来源加载模型。

```bash
python predict.py input.csv predictions.csv --model logit
```

可选 `logit`、`linear`、`rbf`、`forest` 和 `knn`。每个模型包都包含训练集标准化器、原始列名和类别顺序。

## 资料与出处

1. [Kaggle 数据表](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) 提供训练及测试特征，分类实验全部基于该表。
2. Reyes-Ortiz J L, Anguita D, Ghio A, Oneto L, Parra X. [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository, 2013. [UCI 数据说明](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) 标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。从原版惯性窗口计算了训练集 RMS、频谱及频带占比。两版表格逐项对齐，没有追加或重复计入样本。
3. Anguita D, Ghio A, Oneto L, Parra X, Reyes-Ortiz J L. A Public Domain Dataset for Human Activity Recognition Using Smartphones. ESANN, 2013.
4. 图表使用 Google Fonts 提供的 [Noto Sans SC](https://github.com/google/fonts/tree/main/ofl/notosanssc)，许可见 [SIL Open Font License](assets/OFL.txt)。
