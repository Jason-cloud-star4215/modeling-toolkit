"""Unit tests for modeling_toolkit and toolkit_additions."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modeling_toolkit import (
    ahp,
    compare_models,
    df_to_latex,
    df_to_markdown,
    entropy_weight,
    gm11,
    plot_correlation_heatmap,
    preprocess_pipeline,
    sensitivity_analysis,
    topsis,
)
from toolkit_additions import (
    agglo_cluster,
    chi2_test,
    knn_classify,
    spearman_matrix,
)


class TestEvaluation:
    def test_ahp_consistent_matrix(self):
        A = [[1, 3, 5], [1 / 3, 1, 2], [1 / 5, 1 / 2, 1]]
        w, cr = ahp(A)
        assert w.shape == (3,)
        assert np.isclose(w.sum(), 1.0)
        assert w[0] > w[1] > w[2] > 0
        assert 0.0 <= cr < 0.1

    def test_ahp_single_criterion_and_validation(self):
        w, cr = ahp([[1.0]])
        assert np.allclose(w, [1.0])
        assert cr == 0.0
        with pytest.raises(ValueError):
            ahp([[1.0, 2.0]])

    def test_entropy_weight_basic_and_constant(self):
        X = np.array([
            [0.80, 0.60, 0.70],
            [0.50, 0.90, 0.40],
            [0.65, 0.55, 0.85],
        ])
        w = entropy_weight(X)
        assert w.shape == (3,)
        assert np.isclose(w.sum(), 1.0)
        assert np.all(w >= 0)

        # Constant matrix falls back to uniform weights instead of NaN
        w_const = entropy_weight(np.ones((4, 3)))
        assert np.allclose(w_const, [1 / 3, 1 / 3, 1 / 3])

    def test_topsis_benefit_and_cost_cols(self):
        X = np.array([
            [10.0, 1.0],  # high benefit, low cost -> best
            [5.0, 5.0],
            [1.0, 10.0],  # low benefit, high cost -> worst
        ])
        scores = topsis(X, weights=[0.5, 0.5], cost_cols=[1])
        assert np.all((scores >= 0.0) & (scores <= 1.0))
        assert scores[0] > scores[1] > scores[2]

        # Identical rows should not produce NaN
        scores_eq = topsis(np.ones((3, 2)), weights=[0.5, 0.5])
        assert np.all(np.isfinite(scores_eq))


class TestForecast:
    def test_gm11_growth_and_constant_series(self):
        x0 = np.array([12.1, 13.2, 14.0, 15.1, 16.0, 17.4])
        predict_aggr, x_hat, forecast = gm11(x0)
        assert callable(predict_aggr)
        assert x_hat.shape == x0.shape
        assert np.isclose(x_hat[0], x0[0])
        rel_err = np.mean(np.abs(x_hat - x0) / x0)
        assert rel_err < 0.03
        fc = forecast(steps=3)
        assert fc.shape == (3,)
        assert np.all(np.diff(fc) > 0)

        # Constant series avoids division by zero
        _, x_hat_c, fc_c = gm11([5.0, 5.0, 5.0, 5.0])
        assert np.all(np.isfinite(x_hat_c))
        assert np.allclose(fc_c(2), [5.0, 5.0])


class TestMLPipeline:
    def test_preprocess_pipeline_numeric_and_categorical_target(self):
        df = pd.DataFrame({
            "num": [1.0, 2.0, np.nan, 4.0, 100.0, 3.0],
            "cat": ["A", "B", None, "A", "B", "A"],
            "target_num": [0, 1, 0, 1, 0, 1],
        })
        raw_copy = df.copy()
        clean, scaler = preprocess_pipeline(df, target_col="target_num")
        assert df.equals(raw_copy)  # original not mutated
        assert clean.isna().sum().sum() == 0
        assert "target_num" in clean.columns
        assert "cat_B" in clean.columns
        assert abs(clean["num"].mean()) < 1e-10
        assert hasattr(scaler, "mean_")

        # Categorical target column must be preserved, not one-hot encoded
        df_cat_target = pd.DataFrame({
            "x": [1.0, 2.0, 3.0, 4.0],
            "grp": ["g1", "g2", "g1", "g2"],
            "label": ["yes", "no", "yes", "no"],
        })
        clean2, _ = preprocess_pipeline(df_cat_target, target_col="label")
        assert "label" in clean2.columns
        assert list(clean2["label"]) == ["yes", "no", "yes", "no"]

    def test_compare_models_classification_and_regression(self):
        wine = load_wine()
        X_tr, X_te, y_tr, y_te = train_test_split(
            wine.data, wine.target, test_size=0.3, random_state=42
        )
        df_cls, best_cls = compare_models(X_tr, X_te, y_tr, y_te, task="classification")
        assert set(["模型", "准确率", "F1-score"]).issubset(df_cls.columns)
        assert len(df_cls) == 3
        assert best_cls in df_cls["模型"].values
        assert df_cls["准确率"].max() > 0.85

        Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
            wine.data[:, 1:], wine.data[:, 0], test_size=0.3, random_state=42
        )
        df_reg, best_reg = compare_models(Xr_tr, Xr_te, yr_tr, yr_te, task="regression")
        assert set(["模型", "MSE", "RMSE", "R2"]).issubset(df_reg.columns)
        assert len(df_reg) == 4
        assert best_reg in df_reg["模型"].values
        assert df_reg["R2"].max() > 0.5

    def test_sensitivity_analysis_and_zero_baseline(self):
        wine = load_wine()
        cols = list(wine.feature_names)
        X_df = pd.DataFrame(wine.data, columns=cols)
        X_tr, X_te, y_tr, _ = train_test_split(X_df, wine.target, test_size=0.3, random_state=42)
        rf = RandomForestRegressor(n_estimators=20, random_state=42).fit(X_tr, y_tr)

        df_sens, fig = sensitivity_analysis(rf, X_te, cols[:2], param_range=(-0.1, 0.1), steps=3)
        plt.close(fig)
        assert df_sens.shape == (3, 2)
        assert np.allclose(df_sens.loc["+0%"].values, 0.0)


class TestOutputsAndAdditions:
    def test_df_to_latex_and_markdown(self):
        df = pd.DataFrame({"Method": ["A", "B"], "Score": [0.91234, 0.84567]})
        latex = df_to_latex(df, caption="Test Table", label="tab:test")
        assert "\\usepackage{booktabs}" in latex
        assert "\\caption{Test Table}" in latex
        assert "\\label{tab:test}" in latex
        assert "\\toprule" in latex

        md = df_to_markdown(df)
        assert "Method" in md and "Score" in md and "|" in md

    def test_plot_correlation_heatmap_creates_parent_dir(self, tmp_path):
        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "c": [4, 3, 2, 1]})
        out_png = tmp_path / "nested" / "corr.png"
        fig = plot_correlation_heatmap(df, figsize=(4, 3), save_path=str(out_png))
        plt.close(fig)
        assert out_png.exists() and out_png.stat().st_size > 0

    def test_toolkit_additions(self):
        rng = np.random.default_rng(42)
        X = np.vstack([rng.normal(-3, 0.5, (20, 2)), rng.normal(3, 0.5, (20, 2))])
        y = np.array([0] * 20 + [1] * 20)

        pred, proba = knn_classify(X[:30], y[:30], X[30:], k=3)
        assert pred.shape == (10,)
        assert np.all((proba >= 0.0) & (proba <= 1.0))
        assert (pred == y[30:]).mean() >= 0.9

        labels = agglo_cluster(X, n_clusters=2)
        assert labels.shape == (40,)
        assert len(set(labels)) == 2

        chi2_res = chi2_test([[30, 10], [10, 30]])
        assert chi2_res["dof"] == 1
        assert chi2_res["p"] < 0.001

        df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [10, 20, 30, 40], "tag": ["a", "b", "c", "d"]})
        sp = spearman_matrix(df)
        assert list(sp.columns) == ["x", "y"]
        assert np.isclose(sp.loc["x", "y"], 1.0)
