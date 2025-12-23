# Social Network Fraud Detection (Tagged.com)

本项目基于 Tagged.com 社交网络数据，面向“刷号/垃圾账号/欺诈账号”等二分类检测任务，包含：

- **图结构可视化**（子图采样、分布对比）
- **传统机器学习**（XGBoost / LightGBM / RandomForest）
- **图神经网络**（GraphSAGE / GAT 变体）
- **对比分析报告**（正常用户 vs 欺诈用户的行为与网络结构差异）

## 目录结构

- `scripts/`
  - `01_data_sampling.py`：从超大原始 CSV 进行采样
  - `02_feature_engineering.py`：构图 + 特征抽取并保存
  - `03_network_visualization.py`：网络可视化
  - `04_model_training.py`：传统模型训练与评估（输出 JSON 报告）
  - `05_analysis_comparison.py`：对比分析与可视化
  - `06_train_gnn.py`：GNN 训练
- `src/`：核心实现（数据处理、特征工程、模型、可视化工具）
- `outputs/`：运行生成的报告与图表（默认不提交到 Git）

## 环境安装

建议使用虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

说明：
- 本仓库默认的 `requirements.txt` 覆盖传统 ML + 可视化的核心依赖。
- 如需运行 `scripts/06_train_gnn.py`（GNN），还需要额外安装 `torch` 与 `torch-geometric`（不同平台/版本安装方式不同，建议参考 PyTorch Geometric 官方文档）。

## 运行流程（典型）

1) 数据采样（从大文件采样为可处理的数据集）

```bash
python scripts/01_data_sampling.py
```

2) 特征工程（构图 + 用户/网络/行为特征抽取）

```bash
python scripts/02_feature_engineering.py
```

3) 训练传统模型并生成报告

```bash
python scripts/04_model_training.py --model xgboost
```

4) 可视化与对比分析

```bash
python scripts/03_network_visualization.py
python scripts/05_analysis_comparison.py
```

## 数据说明

- 原始数据体积较大（例如 `relations.csv` 可达 GB 级），不建议提交到 GitHub。
- 详细字段与来源说明见 `DATASET.md`。

## 输出

`04_model_training.py` 会在 `outputs/reports/` 生成：
- `model_evaluation_report.json`
- 文本报告（classification report 等）

## License

如需开源发布，建议补充 LICENSE（例如 MIT）。
