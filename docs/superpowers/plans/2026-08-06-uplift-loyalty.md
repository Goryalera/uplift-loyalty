# Uplift Loyalty Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible uplift modeling project that answers who should receive promo communication and estimates campaign profit.

**Architecture:** The project is a Python package with CLI experiments. Data loaders normalize Criteo/Hillstrom/synthetic inputs into one schema, models implement a common `UpliftModel` protocol, evaluation/economics modules produce metrics and artifacts, and reports consume saved artifacts.

**Tech Stack:** Python 3.12, pandas, numpy, scipy, scikit-learn, duckdb, pyarrow, pydantic, pyyaml, matplotlib, pytest, ruff, mypy, optional Kaggle/scikit-uplift/causalml/econml.

## Global Constraints

Russian prose in README/reports/comments where useful; English identifiers in code.
`data/` and generated `results/` are ignored by git.
All random seeds come from config.
Feature leakage tests must compare full-data mart against mart rebuilt from transactions cut before `T0`.
Profit uses factual uplift in score bins, not predicted uplift values directly.
Optional causal libraries must not break the main pipeline when absent.

---

### Task 1: Project Scaffold And Config

**Files:**
- Create: `pyproject.toml`, `Makefile`, `.gitignore`
- Create: `configs/data.yaml`, `configs/features.yaml`, `configs/models.yaml`, `configs/economics.yaml`
- Create: `src/uplift_loyalty/__init__.py`, `src/uplift_loyalty/config.py`

**Interfaces:**
- Produces: `load_config(path: str | Path, model: type[T]) -> T`, `DataConfig`, `FeatureConfig`, `ModelConfig`, `EconomicsConfig`

- [ ] Write config tests for loading YAML and default seeds.
- [ ] Implement pydantic config classes and YAML loader.
- [ ] Run `pytest tests/test_config.py -q`.
- [ ] Commit scaffold.

### Task 2: Synthetic Data And DuckDB Feature Mart

**Files:**
- Create: `src/uplift_loyalty/data.py`, `src/uplift_loyalty/features.py`
- Create: `sql/01_schema.sql`, `sql/02_rfm.sql`, `sql/03_dynamics.sql`, `sql/04_basket.sql`, `sql/05_category_profile.sql`, `sql/06_loyalty.sql`, `sql/07_assemble_mart.sql`, `sql/08_quality_checks.sql`, `sql/README.md`
- Create: `tests/test_features.py`, `tests/test_leakage.py`

**Interfaces:**
- Produces: `generate_synthetic_retail(seed: int, n_clients: int) -> RetailData`
- Produces: `build_feature_mart(data: RetailData, cutoff: pd.Timestamp, sql_dir: Path) -> pd.DataFrame`
- Produces: `assert_no_future_data(mart: pd.DataFrame, data: RetailData, cutoff: pd.Timestamp) -> None`

- [ ] Write failing tests for mart shape, required columns, deterministic output, and leakage detection.
- [ ] Implement synthetic transactions with pre/post cutoff rows.
- [ ] Implement DuckDB-backed mart builder using SQL files.
- [ ] Run feature/leakage tests until green.
- [ ] Commit feature mart.

### Task 3: Validation Metrics

**Files:**
- Create: `src/uplift_loyalty/validation.py`
- Create: `tests/test_validation.py`

**Interfaces:**
- Produces: `srm_check(n_treat: int, n_control: int, expected_share: float = 0.5) -> SRMResult`
- Produces: `covariate_balance(features: pd.DataFrame, treatment: np.ndarray, threshold: float = 0.1) -> pd.DataFrame`
- Produces: `aa_split_scores(y: np.ndarray, scores: np.ndarray, n_runs: int, seed: int) -> pd.DataFrame`

- [ ] Write failing tests for SRM pass/fail and SMD for numeric/categorical columns.
- [ ] Implement validation functions.
- [ ] Run validation tests.
- [ ] Commit validation.

### Task 4: Evaluation And Bootstrap

**Files:**
- Create: `src/uplift_loyalty/evaluation.py`
- Create: `tests/test_evaluation.py`

**Interfaces:**
- Produces: `uplift_at_k(y, w, scores, k: float) -> float`
- Produces: `qini_curve(y, w, scores) -> pd.DataFrame`
- Produces: `qini_coefficient(y, w, scores) -> float`
- Produces: `auuc(y, w, scores) -> float`
- Produces: `decile_table(y, w, scores, n_bins: int = 10) -> pd.DataFrame`
- Produces: `bootstrap_metric(y, w, scores, metric_fn, n_bootstrap: int, seed: int) -> dict[str, float]`
- Produces: `paired_bootstrap_delta(y, w, scores_a, scores_b, metric_fn, n_bootstrap: int, seed: int) -> dict[str, float]`

- [ ] Write failing tests for ideal/random/reversed rankings and edge cases.
- [ ] Implement metric functions with explicit empty-group handling.
- [ ] Run evaluation tests.
- [ ] Commit evaluation.

### Task 5: Models And Registry

**Files:**
- Create: `src/uplift_loyalty/models/__init__.py`, `base.py`, `baseline.py`, `meta.py`, `transformed.py`, `trees.py`, `dr.py`
- Create: `tests/test_models.py`

**Interfaces:**
- Produces: `UpliftModel.fit(X, y, w) -> UpliftModel`
- Produces: `UpliftModel.predict_uplift(X) -> np.ndarray`
- Produces: `get_model_registry() -> dict[str, type[UpliftModel]]`

- [ ] Write failing tests that every required model returns finite scores and positive Qini on strong synthetic effect.
- [ ] Implement random, propensity, S/T/X learner, transformed outcome.
- [ ] Implement optional wrappers that raise `OptionalDependencyMissing` only when selected.
- [ ] Run model tests.
- [ ] Commit models.

### Task 6: Economics And Experiment Design

**Files:**
- Create: `src/uplift_loyalty/economics.py`, `src/uplift_loyalty/experiment_design.py`
- Create: `tests/test_economics.py`, `tests/test_experiment_design.py`

**Interfaces:**
- Produces: `profit_curve(y, w, scores, margin: float, cost: float, n_bins: int = 20) -> pd.DataFrame`
- Produces: `optimal_threshold(curve: pd.DataFrame) -> dict[str, float]`
- Produces: `compare_policies(y, w, uplift_scores, propensity_scores, margin, cost) -> pd.DataFrame`
- Produces: `sensitivity_analysis(y, w, scores, margin_grid, cost_grid) -> pd.DataFrame`
- Produces: `required_sample_size(baseline_profit_per_client, expected_lift, power=0.8, alpha=0.05) -> int`
- Produces: `mde(n_per_group, baseline_profit_per_client, power=0.8, alpha=0.05) -> float`

- [ ] Write failing tests for known optimum, zero/high cost behavior, sample size monotonicity.
- [ ] Implement economics functions using factual binned uplift.
- [ ] Implement sample-size formula and simulation helper.
- [ ] Run economics tests.
- [ ] Commit economics.

### Task 7: Pipeline, Plots, Reports

**Files:**
- Create: `experiments/run_pipeline.py`, `experiments/compare_models.py`
- Create: `src/uplift_loyalty/plots.py`, `src/uplift_loyalty/report.py`
- Create: `README.md`, `reports/model_card.md`, `reports/decision_memo.md`, `tests/test_end_to_end.py`

**Interfaces:**
- Produces CLI: `python experiments/run_pipeline.py --config configs/data.yaml --sample-size 5000`
- Produces artifacts: `results/metrics.json`, `results/model_comparison.csv`, `results/profit_curve.csv`, `reports/figures/*.png`

- [ ] Write failing end-to-end test against synthetic sample.
- [ ] Implement pipeline orchestration.
- [ ] Implement required plots with matplotlib.
- [ ] Generate reports from saved metrics.
- [ ] Run `ruff check .`, `mypy src`, `pytest`.
- [ ] Commit final project.
