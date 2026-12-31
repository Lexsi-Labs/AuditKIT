"""``Experiment.significance(metric)`` compares the best two runs *on that metric*, following its direction."""
from __future__ import annotations

import auditkit as ak
from auditkit import Sample
from auditkit.model import CallableModel

DATA = [Sample(input=f"q{i}", target="a") for i in range(20)]


@ak.scorer(direction=ak.Direction.MINIMIZE)
def err(sample, output):
    return 0.0 if output == "a" else 1.0


@ak.scorer(direction=ak.Direction.MAXIMIZE)
def acc(sample, output):
    return 1.0 if output == "a" else 0.0


def _run(p):
    # every p-th answer is wrong, so a larger p means a better run; `err` comes first, so it is the run's primary score
    def f(prompts):
        return ["b" if int(x[1:]) % p == 0 else "a" for x in prompts]
    return ak.evaluate(DATA, model=CallableModel(f, name=f"m{p}"), scorers=[err, acc], cache=False)


def _exp():
    e = ak.Experiment("x")
    for p in (2, 3, 5):
        e.add(_run(p))
    return e


def test_a_lower_is_better_metric_compares_its_two_best_runs():
    e = _exp()
    by_p = {r.model_spec: r for r in e.runs}
    best, second = by_p["m5"], by_p["m3"]
    out = e.significance("err")
    assert out["metric"] == "err"
    assert (out["baseline"], out["contrast"]) == (best.run_id, second.run_id)


def test_a_higher_is_better_metric_compares_its_two_best_runs():
    e = _exp()
    by_p = {r.model_spec: r for r in e.runs}
    out = e.significance("acc")
    assert (out["baseline"], out["contrast"]) == (by_p["m5"].run_id, by_p["m3"].run_id)


def test_the_two_metrics_agree_on_which_runs_are_best():
    e = _exp()
    a, b = e.significance("acc"), e.significance("err")
    assert (a["baseline"], a["contrast"]) == (b["baseline"], b["contrast"])
    assert a["delta"] == b["delta"] or a["delta"] == -b["delta"]


def test_runs_that_did_not_measure_the_metric_are_left_out():
    e = _exp()
    out = e.significance("nonexistent")
    assert "error" in out and "nonexistent" in out["error"]
