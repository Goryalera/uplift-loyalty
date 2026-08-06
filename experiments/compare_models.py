from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd


def main() -> None:
    path = Path("results/model_comparison.csv")
    if not path.exists():
        raise SystemExit("Run experiments/run_pipeline.py first.")
    print(pd.read_csv(path).to_string(index=False))


if __name__ == "__main__":
    main()
