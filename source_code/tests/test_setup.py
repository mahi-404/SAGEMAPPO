"""Phase 0 sanity tests: seeding, config loading, CSV logging."""

import random

import numpy as np
import pytest

from utils.checkpoint import load_json, save_json
from utils.config import config_id, load_config
from utils.logger import CSVLogger
from utils.seed import set_seed


def test_seed_is_reproducible():
    set_seed(42)
    a = (random.random(), float(np.random.rand()))
    set_seed(42)
    b = (random.random(), float(np.random.rand()))
    assert a == b


def test_seed_rejects_negative():
    with pytest.raises(ValueError):
        set_seed(-1)


def test_config_defaults():
    cfg = load_config()
    assert cfg["system"]["N_AMM"] == 3
    assert cfg["system"]["M_AP"] == 3
    assert cfg["system"]["DNN_LAYERS"] == 4
    assert cfg["training"]["ROLLOUT_HORIZON"] == 128
    assert cfg["experiment"]["seed"] == 42


def test_config_override_and_id():
    base = load_config()
    other = load_config(overrides={"system": {"N_AMM": 5}})
    assert other["system"]["N_AMM"] == 5
    assert other["system"]["M_AP"] == 3  # untouched keys preserved
    assert base["experiment"]["config_id"] != other["experiment"]["config_id"]
    assert config_id(base) == base["experiment"]["config_id"]


def test_csv_logger(tmp_path):
    log = CSVLogger(tmp_path / "m.csv")
    log.log({"episode": 0, "reward": 1.0})
    log.log({"episode": 1, "reward": 2.0})
    with pytest.raises(ValueError):
        log.log({"episode": 2})
    lines = (tmp_path / "m.csv").read_text().strip().splitlines()
    assert lines[0] == "episode,reward"
    assert len(lines) == 3


def test_json_roundtrip(tmp_path):
    save_json({"lambda_url": 0.0}, tmp_path / "d.json")
    assert load_json(tmp_path / "d.json") == {"lambda_url": 0.0}
