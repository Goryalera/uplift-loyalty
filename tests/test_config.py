from pathlib import Path

from uplift_loyalty.config import DataConfig, load_config


def test_load_config_reads_yaml_into_pydantic_model(tmp_path: Path):
    config_path = tmp_path / "data.yaml"
    config_path.write_text("dataset: synthetic_retail\nseed: 123\nsample_size: 77\n", encoding="utf-8")

    config = load_config(config_path, DataConfig)

    assert config.dataset == "synthetic_retail"
    assert config.seed == 123
    assert config.sample_size == 77
