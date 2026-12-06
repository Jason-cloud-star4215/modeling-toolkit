# modeling-toolkit

[![CI](https://github.com/Jason-cloud-star4215/modeling-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/Jason-cloud-star4215/modeling-toolkit/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](#快速开始)

数学建模竞赛常用方法工具箱：一份开箱即用的 Python 实现集合，覆盖评价、预测、优化演示、机器学习对比、敏感性分析、统计检验与论文表格导出。沉淀自 2026 年全国大学生数学建模竞赛（CUMCM）备赛与实战。

## 模块与功能

**评价类**（`modeling_toolkit.py`）
- `ahp(compare_matrix)` — 层次分析法 AHP 求权重与一致性比率 `CR`
- `entropy_weight(X)` — 熵权法客观赋权
- `topsis(X, weights, cost_cols)` — TOPSIS 综合评价（支持成本型指标正向化）

**预测与优化示例**（`modeling_toolkit.py`）
- `gm11(x0)` — 灰色预测 GM(1,1)（返回累加预测、拟合还原序列与多步外推函数）
- `demo_forecast()` / `demo_optimization()` / `demo_classification()` — 多元线性回归、ARIMA、MLP、线性规划 / 整数规划（`scipy.optimize.linprog` / `milp`）、GA / PSO、SVM / K-Means / 决策树可运行示例

**机器学习流水线与可视化**（`modeling_toolkit.py`）
- `preprocess_pipeline(df, target_col)` — 数值列缺失值填充 + IQR 截尾 + 分类列 One-Hot + 标准化一条龙（不修改原 DataFrame，保留目标列）
- `compare_models(X_train, X_test, y_train, y_test, task)` — 一键对比回归 / 分类多模型（Linear/Ridge/Logistic + RandomForest + XGBoost）并输出指标表
- `sensitivity_analysis(model, X, param_cols, param_range, steps)` — 参数扰动敏感性分析并绘折线图
- `plot_correlation_heatmap(df, figsize, save_path)` — 特征相关性下三角热力图（自动创建输出目录）

**统计检验与聚类分类补充**（`toolkit_additions.py`）
- `knn_classify(X_train, y_train, X_test, k, weights)` — KNN 分类与最大类概率输出
- `agglo_cluster(X, n_clusters, linkage)` — 内置标准化的层次聚类
- `chi2_test(table)` — 列联表卡方独立性检验（返回 `chi2 / p / dof`）
- `spearman_matrix(df)` — 数值列 Spearman 秩相关矩阵

**论文输出工具**（`modeling_toolkit.py`）
- `df_to_latex(df, caption, label)` — DataFrame 一键转 `booktabs` LaTeX 三线表
- `df_to_markdown(df)` — DataFrame 一键转 GitHub 风格 Markdown 表格

## 快速开始

```bash
python -m venv .venv
# Windows
.venv\Scripts\pip install -r requirements.txt
# Linux / macOS
# .venv/bin/pip install -r requirements.txt

python demo.py               # 跑通 wine 数据集全链路验收演示（约 10 秒）
python modeling_toolkit.py   # 运行评价 / 预测 / 优化 / 分类聚类合成数据示例
python toolkit_additions.py  # 补充工具模块自检
```

## 运行测试

```bash
pip install pytest
pytest -v
```

GitHub Actions CI 在每次推送 `main` 与 PR 时自动在 Python 3.11 / 3.12 上执行全部单元测试及三个演示脚本。

## 依赖

见 `requirements.txt`（`numpy` / `scipy` / `pandas` / `scikit-learn` / `statsmodels` / `xgboost` / `matplotlib` / `seaborn` / `jinja2` / `tabulate`）。

## 说明

- 本仓库沉淀可复用通用建模与检验工具函数；2026 CUMCM 完整赛题解法、论文与数值对账记录存放于独立私有仓库。
- 欢迎提 issue 反馈边界条件或改进建议。
