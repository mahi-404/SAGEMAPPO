import json

import numpy as np
import pytest

from evaluation.statistical_summary import collect, md_table, summarize
from experiments.common import new_run_dir, write_manifest
from experiments.run_all_experiments import run_ippo, run_sage, run_training_free
from utils.config import load_config
from visualization.plot_all_results import bar_graphs, convergence_graphs, v_graphs


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/config.yaml", overrides={"training": {"STEPS_PER_EPISODE": 8}, "evaluation": {"episodes": 1}})


@pytest.fixture(scope="module")
def root(cfg, tmp_path_factory):
    r = tmp_path_factory.mktemp("res")
    for s in (1, 2):
        run_sage(cfg, s, "t", r, False, 2); run_sage(cfg, s, "t", r, True, 2)
        run_ippo(cfg, s, "t", r, 2)
        for n in ("lyapunov_greedy", "heuristic", "random"):
            run_training_free(cfg, n, s, "t", r)
    return r


def test_layout_and_manifest(root):
    d = root / "sage_mappo" / "t" / "1"
    m = json.loads((d / "manifest.json").read_text())
    for k in ("algorithm", "seed", "N", "M", "L", "episodes", "steps_per_episode", "V", "gamma", "gae_lambda",
              "clip_epsilon", "entropy_coef", "lr_actor", "lr_critic", "dual_lr"):
        assert k in m
    assert m["seed"] == 1 and m["reset_queues_each_episode"] is False
    assert json.loads((root / "sage_mappo" / "t_reset_queues" / "1" / "manifest.json").read_text())["reset_queues_each_episode"] is True
    assert (d / "config.yaml").exists() and (d / "eval.json").exists()


def test_never_overwrites(cfg, root):
    with pytest.raises(FileExistsError):
        run_training_free(cfg, "heuristic", 1, "t", root)
    with pytest.raises(FileExistsError):
        new_run_dir(root, "sage_mappo", "t", 1)


def test_resume_skips_done_and_evaluates_only(cfg, root, tmp_path):
    d = run_sage(cfg, 1, "t", root, False, 2, resume=True)      # done: nothing retrained
    assert (d / "eval.json").exists()
    mt = (d / "train_log.csv").stat().st_mtime
    run_sage(cfg, 1, "t", root, False, 2, resume=True)
    assert (d / "train_log.csv").stat().st_mtime == mt
    # trained-but-unevaluated run is evaluated without retraining
    run_sage(cfg, 5, "r", tmp_path, False, 2)
    (tmp_path / "sage_mappo" / "r" / "5" / "eval.json").unlink()
    mt = (tmp_path / "sage_mappo" / "r" / "5" / "train_log.csv").stat().st_mtime
    d2 = run_sage(cfg, 5, "r", tmp_path, False, 2, resume=True)
    assert (d2 / "eval.json").exists() and (d2 / "train_log.csv").stat().st_mtime == mt


def test_reset_variant_differs_from_carry_protocol(root):
    e = json.loads((root / "heuristic" / "t" / "1" / "eval.json").read_text())
    assert set(e) == {"carry", "reset"}
    s = json.loads((root / "sage_mappo" / "t" / "1" / "eval.json").read_text())
    assert set(s["carry"]) == {"deterministic", "sampled"}


def test_summary_across_seeds(root):
    r = summarize(root, "sage_mappo", "t", "carry", "deterministic")
    assert r["seeds"] == [1, 2] and r["stats"]["mission_utility"]["n"] == 2
    per = collect(root, "sage_mappo", "t", "carry", "deterministic")
    assert r["stats"]["mission_utility"]["mean"] == pytest.approx(np.mean([per[1]["mission_utility"], per[2]["mission_utility"]]))
    assert "sage" in md_table({"sage": r}, ["mission_utility"])
    with pytest.raises(FileNotFoundError):
        summarize(root, "sage_mappo", "nope", "carry", "deterministic")


def test_plots_written(root, tmp_path):
    p = bar_graphs(root, "t", "carry", tmp_path, "deterministic")
    assert len(p) == 10 and all((tmp_path / x.split("/")[-1]).exists() for x in p)
    c = convergence_graphs(root, "t", "carry", tmp_path)
    assert len(c) >= 5
    assert v_graphs(root, tmp_path) == []       # no V experiments in this fixture
