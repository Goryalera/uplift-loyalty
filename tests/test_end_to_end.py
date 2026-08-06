import json
from pathlib import Path

from uplift_loyalty.report import run_synthetic_pipeline


def test_synthetic_pipeline_writes_expected_artifacts(tmp_path: Path):
    artifacts = run_synthetic_pipeline(results_dir=tmp_path / "results", reports_dir=tmp_path / "reports", seed=5, n_clients=300)

    assert artifacts.metrics_path.exists()
    assert artifacts.model_comparison_path.exists()
    assert artifacts.profit_curve_path.exists()
    assert (tmp_path / "reports" / "decision_memo.md").exists()
    assert len(list((tmp_path / "reports" / "figures").glob("*.png"))) >= 5

    metrics = json.loads(artifacts.metrics_path.read_text(encoding="utf-8"))
    assert "best_model" in metrics
    assert "optimal_coverage" in metrics
