"""Experiment.leaderboard follows the metric's direction and puts non-finite values last."""
from __future__ import annotations

import math

from auditkit.experiment import Experiment
from auditkit.report import Prediction, RunResult


def _run(rid, headline, *, direction="maximize", metric="m"):
    pred = Prediction(run_id=rid, task="t", sample_id="0", prompt="", raw_output="", parsed_answer="",
                      expected="", correct=None, score=headline.get(metric),
                      metadata={"scores": [{"name": metric, "value": headline.get(metric), "direction": direction}]})
    return RunResult(run_id=rid, fingerprint=rid, stats={}, predictions=[pred], headline=headline)


def _order(runs):
    exp = Experiment("e")
    for r in runs:
        exp.add(r)
    return [row["run_id"] for row in exp.leaderboard()]


def test_higher_is_better_lists_the_highest_first():
    assert _order([_run("a", {"m": 0.2}), _run("b", {"m": 0.9}), _run("c", {"m": 0.5})]) == ["b", "c", "a"]


def test_lower_is_better_lists_the_lowest_first():
    runs = [_run("a", {"m": 0.2}, direction="minimize"), _run("b", {"m": 0.9}, direction="minimize"),
            _run("c", {"m": 0.5}, direction="minimize")]
    assert _order(runs) == ["a", "c", "b"]


def test_nan_and_missing_are_listed_last_and_do_not_disturb_the_rest():
    runs = [_run("a", {"m": 0.2}), _run("n", {"m": math.nan}), _run("b", {"m": 0.9}), _run("x", {}), _run("c", {"m": 0.5})]
    assert _order(runs) == ["b", "c", "a", "n", "x"]


def test_nan_does_not_win_a_lower_is_better_metric():
    runs = [_run("n", {"m": math.nan}, direction="minimize"), _run("a", {"m": 0.3}, direction="minimize"),
            _run("b", {"m": 0.1}, direction="minimize")]
    assert _order(runs) == ["b", "a", "n"]


def test_ak_compare_leaderboard_follows_the_direction_too():
    import auditkit as ak

    runs = [_run("a", {"m": 0.2}, direction="minimize"), _run("b", {"m": 0.9}, direction="minimize"),
            _run("n", {"m": math.nan}, direction="minimize")]
    assert [r["run_id"] for r in ak.compare(runs, metric="m")] == ["a", "b", "n"]
