"""Benchmark regression model registry and Phase 06 experiment specifications."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from cardekho.cleaning_rules import CATEGORICAL_DOMAIN_COLUMNS

RANDOM_STATE = 42


@dataclass(frozen=True)
class ModelExperimentSpec:
    """Immutable specification for a single Phase 06 CV/validation experiment."""

    experiment_id: str
    model_family: str
    model_variant: str
    preprocessing_mode: str
    target_transform: str
    estimator_params: tuple[tuple[str, Any], ...]
    rationale: str
    is_baseline: bool = False

    def params_dict(self) -> dict[str, Any]:
        """Return estimator constructor parameters as a mutable dict."""
        return dict(self.estimator_params)


def _catboost_base_params(
    *,
    iterations: int = 250,
    learning_rate: float = 0.07,
    depth: int = 6,
    cat_features: tuple[str, ...] | None = None,
) -> tuple[tuple[str, Any], ...]:
    items: list[tuple[str, Any]] = [
        ("iterations", iterations),
        ("learning_rate", learning_rate),
        ("depth", depth),
        ("loss_function", "RMSE"),
        ("random_seed", RANDOM_STATE),
        ("thread_count", -1),
        ("verbose", 0),
        ("allow_writing_files", False),
    ]
    if cat_features is not None:
        # Tuple preserves sklearn.base.clone() parameter identity invariants in CatBoost 1.2.x
        items.append(("cat_features", tuple(cat_features)))
    return tuple(items)


def build_estimator_from_spec(spec: ModelExperimentSpec) -> BaseEstimator:
    """Instantiate a fresh, cloneable regression estimator for ``spec``."""
    params = spec.params_dict()
    family = spec.model_family

    if family == "DummyRegressor":
        return DummyRegressor(**params)
    if family == "LinearRegression":
        return LinearRegression(**params)
    if family == "DecisionTreeRegressor":
        return DecisionTreeRegressor(**params)
    if family == "RandomForestRegressor":
        return RandomForestRegressor(**params)
    if family == "SVR":
        return SVR(**params)
    if family == "XGBRegressor":
        return XGBRegressor(**params)
    if family == "CatBoostRegressor":
        return CatBoostRegressor(**params)
    raise ValueError(f"Unsupported model_family '{family}' in {spec.experiment_id}.")


def get_phase06_experiment_registry() -> tuple[ModelExperimentSpec, ...]:
    """Return the rational, non-exhaustive Phase 06 benchmark experiment matrix."""
    xgb_base_params: tuple[tuple[str, Any], ...] = (
        ("n_estimators", 300),
        ("learning_rate", 0.05),
        ("max_depth", 6),
        ("subsample", 0.8),
        ("colsample_bytree", 0.8),
        ("reg_lambda", 1.0),
        ("tree_method", "hist"),
        ("random_state", RANDOM_STATE),
        ("n_jobs", -1),
        ("verbosity", 0),
    )
    rf_base_params: tuple[tuple[str, Any], ...] = (
        ("n_estimators", 150),
        ("max_depth", None),
        ("min_samples_leaf", 2),
        ("random_state", RANDOM_STATE),
        ("n_jobs", -1),
    )
    dt_base_params: tuple[tuple[str, Any], ...] = (
        ("max_depth", 12),
        ("min_samples_leaf", 5),
        ("random_state", RANDOM_STATE),
    )
    svr_base_params: tuple[tuple[str, Any], ...] = (
        ("kernel", "rbf"),
        ("C", 10.0),
        ("gamma", "scale"),
        ("epsilon", 0.1),
        ("cache_size", 1000),
    )

    return (
        # 1. Baselines (DummyRegressor)
        ModelExperimentSpec(
            experiment_id="P06-01-DUMMY-MEDIAN-RAW",
            model_family="DummyRegressor",
            model_variant="DummyRegressor(median)",
            preprocessing_mode="config_a_baseline",
            target_transform="raw",
            estimator_params=(("strategy", "median"),),
            rationale="Non-parametric INR median baseline establishing lower performance bound.",
            is_baseline=True,
        ),
        ModelExperimentSpec(
            experiment_id="P06-02-DUMMY-MEAN-RAW",
            model_family="DummyRegressor",
            model_variant="DummyRegressor(mean)",
            preprocessing_mode="config_a_baseline",
            target_transform="raw",
            estimator_params=(("strategy", "mean"),),
            rationale="Mean INR baseline isolating RMSE vs MAE behavior under right-skewed prices.",
            is_baseline=True,
        ),
        ModelExperimentSpec(
            experiment_id="P06-03-DUMMY-MEDIAN-LOG1P",
            model_family="DummyRegressor",
            model_variant="DummyRegressor(median)",
            preprocessing_mode="config_a_baseline",
            target_transform="log1p",
            estimator_params=(("strategy", "median"),),
            rationale="Verifies log1p/expm1 inverse consistency on constant median baseline.",
            is_baseline=True,
        ),
        # 2. LinearRegression (requires numeric scaling; raw vs log1p + preprocessing matrix)
        ModelExperimentSpec(
            experiment_id="P06-04-LINEAR-STD-RAW",
            model_family="LinearRegression",
            model_variant="LinearRegression",
            preprocessing_mode="config_b_standard",
            target_transform="raw",
            estimator_params=(),
            rationale="Parametric linear baseline on raw INR with StandardScaler + standard OHE.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-05-LINEAR-STD-LOG1P",
            model_family="LinearRegression",
            model_variant="LinearRegression",
            preprocessing_mode="config_b_standard",
            target_transform="log1p",
            estimator_params=(),
            rationale="Linear regression with log1p target to stabilize right-skewed INR variance.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-06-LINEAR-ROBUST-LOG1P",
            model_family="LinearRegression",
            model_variant="LinearRegression",
            preprocessing_mode="config_c_robust",
            target_transform="log1p",
            estimator_params=(),
            rationale=(
                "Tests RobustScaler resistance to extreme odometer outliers vs StandardScaler."
            ),
        ),
        ModelExperimentSpec(
            experiment_id="P06-07-LINEAR-CLIPSTD-LOG1P",
            model_family="LinearRegression",
            model_variant="LinearRegression",
            preprocessing_mode="config_g_clipped_standard",
            target_transform="log1p",
            estimator_params=(),
            rationale="Evaluates 1%-99% training-fold quantile clipping with StandardScaler.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-08-LINEAR-RARESTD-LOG1P",
            model_family="LinearRegression",
            model_variant="LinearRegression",
            preprocessing_mode="rare_grouped_standard",
            target_transform="log1p",
            estimator_params=(),
            rationale="Tests rare-category grouping (min_frequency=20) to reduce OHE sparsity.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-09-LINEAR-ENGSTD-LOG1P",
            model_family="LinearRegression",
            model_variant="LinearRegression",
            preprocessing_mode="config_i_engineered_standard",
            target_transform="log1p",
            estimator_params=(),
            rationale="Evaluates all Phase 05 domain engineered features (incl. log1p_*) on OLS.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-10-LINEAR-ENGNOLOG-LOG1P",
            model_family="LinearRegression",
            model_variant="LinearRegression",
            preprocessing_mode="engineered_no_log1p_standard",
            target_transform="log1p",
            estimator_params=(),
            rationale="Ablates log1p_km_driven/log1p_* features while keeping ratio/interaction.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-11-LINEAR-PCA95-LOG1P",
            model_family="LinearRegression",
            model_variant="LinearRegression",
            preprocessing_mode="pca_numeric_95_plus_ohe",
            target_transform="log1p",
            estimator_params=(),
            rationale=(
                "Experimental numeric PCA (95% variance) + OHE comparison vs raw numeric OLS."
            ),
        ),
        # 3. SVR (RBF kernel; requires numeric scaling)
        ModelExperimentSpec(
            experiment_id="P06-12-SVR-STD-RAW",
            model_family="SVR",
            model_variant="SVR(rbf,C=10)",
            preprocessing_mode="config_b_standard",
            target_transform="raw",
            estimator_params=svr_base_params,
            rationale="Demonstrates SVR(rbf) sensitivity when target remains unscaled INR.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-13-SVR-STD-LOG1P",
            model_family="SVR",
            model_variant="SVR(rbf,C=10)",
            preprocessing_mode="config_b_standard",
            target_transform="log1p",
            estimator_params=svr_base_params,
            rationale="Baseline RBF SVR with StandardScaler and log1p target scale.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-14-SVR-ROBUST-LOG1P",
            model_family="SVR",
            model_variant="SVR(rbf,C=10)",
            preprocessing_mode="config_c_robust",
            target_transform="log1p",
            estimator_params=svr_base_params,
            rationale="Evaluates RobustScaler against StandardScaler for RBF kernel distances.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-15-SVR-ENGSTD-LOG1P",
            model_family="SVR",
            model_variant="SVR(rbf,C=10)",
            preprocessing_mode="config_i_engineered_standard",
            target_transform="log1p",
            estimator_params=svr_base_params,
            rationale="Evaluates Phase 05 engineered features with StandardScaler for RBF SVR.",
        ),
        # 4. DecisionTreeRegressor (tree-based no scaling)
        ModelExperimentSpec(
            experiment_id="P06-16-DT-BASE-RAW",
            model_family="DecisionTreeRegressor",
            model_variant="DecisionTree(depth=12,leaf=5)",
            preprocessing_mode="config_a_baseline",
            target_transform="raw",
            estimator_params=dt_base_params,
            rationale="Single tree baseline without scaling on raw INR target.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-17-DT-BASE-LOG1P",
            model_family="DecisionTreeRegressor",
            model_variant="DecisionTree(depth=12,leaf=5)",
            preprocessing_mode="config_a_baseline",
            target_transform="log1p",
            estimator_params=dt_base_params,
            rationale="Single tree baseline without scaling on log1p target.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-18-DT-ENGNOLOG-LOG1P",
            model_family="DecisionTreeRegressor",
            model_variant="DecisionTree(depth=12,leaf=5)",
            preprocessing_mode="engineered_no_log1p_unscaled",
            target_transform="log1p",
            estimator_params=dt_base_params,
            rationale="Tests ratio/interaction domain features on single regularized tree.",
        ),
        # 5. RandomForestRegressor (tree-based no scaling)
        ModelExperimentSpec(
            experiment_id="P06-19-RF-BASE-RAW",
            model_family="RandomForestRegressor",
            model_variant="RandomForest(n=150,leaf=2)",
            preprocessing_mode="config_a_baseline",
            target_transform="raw",
            estimator_params=rf_base_params,
            rationale="Bagged ensemble baseline without scaling on raw INR target.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-20-RF-BASE-LOG1P",
            model_family="RandomForestRegressor",
            model_variant="RandomForest(n=150,leaf=2)",
            preprocessing_mode="config_a_baseline",
            target_transform="log1p",
            estimator_params=rf_base_params,
            rationale="Bagged ensemble baseline without scaling on log1p target.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-21-RF-RARE-LOG1P",
            model_family="RandomForestRegressor",
            model_variant="RandomForest(n=150,leaf=2)",
            preprocessing_mode="config_f_rare_grouped_ohe",
            target_transform="log1p",
            estimator_params=rf_base_params,
            rationale="Tests rare-category OHE (min_frequency=20) impact on RandomForest.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-22-RF-ENGNOLOG-LOG1P",
            model_family="RandomForestRegressor",
            model_variant="RandomForest(n=150,leaf=2)",
            preprocessing_mode="engineered_no_log1p_unscaled",
            target_transform="log1p",
            estimator_params=rf_base_params,
            rationale="Tests engineered ratio/interaction features excluding log1p_* transforms.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-23-RF-ENGALL-LOG1P",
            model_family="RandomForestRegressor",
            model_variant="RandomForest(n=150,leaf=2)",
            preprocessing_mode="engineered_all_unscaled",
            target_transform="log1p",
            estimator_params=rf_base_params,
            rationale="Empirically compares adding log1p_km_driven/log1p_* vs no-log1p engineered.",
        ),
        # 6. XGBRegressor (gradient boosted trees, no scaling)
        ModelExperimentSpec(
            experiment_id="P06-24-XGB-BASE-RAW",
            model_family="XGBRegressor",
            model_variant="XGBRegressor(n=300,lr=0.05,d=6)",
            preprocessing_mode="config_a_baseline",
            target_transform="raw",
            estimator_params=xgb_base_params,
            rationale="Gradient-boosted OHE baseline on raw INR target without scaling.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-25-XGB-BASE-LOG1P",
            model_family="XGBRegressor",
            model_variant="XGBRegressor(n=300,lr=0.05,d=6)",
            preprocessing_mode="config_a_baseline",
            target_transform="log1p",
            estimator_params=xgb_base_params,
            rationale="Gradient-boosted OHE baseline on log1p target without scaling.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-26-XGB-RARE-LOG1P",
            model_family="XGBRegressor",
            model_variant="XGBRegressor(n=300,lr=0.05,d=6)",
            preprocessing_mode="config_f_rare_grouped_ohe",
            target_transform="log1p",
            estimator_params=xgb_base_params,
            rationale="Evaluates rare-category OHE grouping impact on XGBoost splits.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-27-XGB-ENGNOLOG-LOG1P",
            model_family="XGBRegressor",
            model_variant="XGBRegressor(n=300,lr=0.05,d=6)",
            preprocessing_mode="engineered_no_log1p_unscaled",
            target_transform="log1p",
            estimator_params=xgb_base_params,
            rationale="Tests engineered ratio/interaction features excluding log1p_* on XGBoost.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-28-XGB-ENGALL-LOG1P",
            model_family="XGBRegressor",
            model_variant="XGBRegressor(n=300,lr=0.05,d=6)",
            preprocessing_mode="engineered_all_unscaled",
            target_transform="log1p",
            estimator_params=xgb_base_params,
            rationale="Empirically tests adding log1p_km_driven/log1p_* features on XGBoost.",
        ),
        # 7. CatBoostRegressor (OHE alternative + native categorical experiments)
        ModelExperimentSpec(
            experiment_id="P06-29-CAT-OHE-LOG1P",
            model_family="CatBoostRegressor",
            model_variant="CatBoost(OHE,iter=200,d=6)",
            preprocessing_mode="config_a_baseline",
            target_transform="log1p",
            estimator_params=_catboost_base_params(iterations=200, learning_rate=0.08),
            rationale="OHE CatBoost alternative comparable directly against OHE XGB/RF.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-30-CAT-NATIVE-RAW",
            model_family="CatBoostRegressor",
            model_variant="CatBoost(NativeCat,iter=200,d=6)",
            preprocessing_mode="native_catboost_base",
            target_transform="raw",
            estimator_params=_catboost_base_params(
                iterations=200, learning_rate=0.08, cat_features=CATEGORICAL_DOMAIN_COLUMNS
            ),
            rationale="Native categorical CatBoost on raw INR using fold-imputed categoricals.",
        ),
        ModelExperimentSpec(
            experiment_id="P06-31-CAT-NATIVE-LOG1P",
            model_family="CatBoostRegressor",
            model_variant="CatBoost(NativeCat,iter=200,d=6)",
            preprocessing_mode="native_catboost_base",
            target_transform="log1p",
            estimator_params=_catboost_base_params(
                iterations=200, learning_rate=0.08, cat_features=CATEGORICAL_DOMAIN_COLUMNS
            ),
            rationale="Native categorical CatBoost on log1p target (no OHE sparsity).",
        ),
        ModelExperimentSpec(
            experiment_id="P06-32-CAT-NATIVE-ENGNOLOG-LOG1P",
            model_family="CatBoostRegressor",
            model_variant="CatBoost(NativeCat,iter=200,d=6)",
            preprocessing_mode="native_catboost_engineered_no_log1p",
            target_transform="log1p",
            estimator_params=_catboost_base_params(
                iterations=200, learning_rate=0.08, cat_features=CATEGORICAL_DOMAIN_COLUMNS
            ),
            rationale="Native CatBoost + domain ratio/interaction features (without log1p_*).",
        ),
        ModelExperimentSpec(
            experiment_id="P06-33-CAT-NATIVE-ENGALL-LOG1P",
            model_family="CatBoostRegressor",
            model_variant="CatBoost(NativeCat,iter=200,d=6)",
            preprocessing_mode="native_catboost_engineered_all",
            target_transform="log1p",
            estimator_params=_catboost_base_params(
                iterations=200, learning_rate=0.08, cat_features=CATEGORICAL_DOMAIN_COLUMNS
            ),
            rationale="Native CatBoost + full 6 engineered features vs no-log1p ablation.",
        ),
    )
