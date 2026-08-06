from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uplift_loyalty.config import DataConfig, EconomicsConfig, load_config
from uplift_loyalty.report import run_synthetic_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--economics-config", default="configs/economics.yaml")
    parser.add_argument("--sample-size", type=int, default=None)
    args = parser.parse_args()

    data_config = load_config(args.data_config, DataConfig)
    economics = load_config(args.economics_config, EconomicsConfig)
    if data_config.dataset != "synthetic_retail":
        raise NotImplementedError(
            "Use synthetic_retail for local smoke runs. Download Kaggle Criteo into data/ "
            "and extend the loader for full production analysis."
        )
    sample_size = args.sample_size or data_config.sample_size
    run_synthetic_pipeline(
        results_dir=Path(data_config.results_dir),
        reports_dir=Path("reports"),
        seed=data_config.seed,
        n_clients=sample_size,
        margin=economics.margin,
        cost=economics.communication_cost,
    )


if __name__ == "__main__":
    main()
