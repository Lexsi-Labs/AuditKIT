"""paired_bootstrap: the p-value must separate a real effect from noise."""

from __future__ import annotations

import random

from auditkit._bootstrap import paired_bootstrap


def test_large_effect_is_significant():
    rng = random.Random(1)
    pairs = [(rng.random() * 0.2, 0.7 + rng.random() * 0.2) for _ in range(50)]
    out = paired_bootstrap(pairs)
    assert out["delta"] > 0.5 and out["p_value"] < 0.01 and out["significant"] is True


def test_noise_is_not_significant():
    rng = random.Random(2)
    pairs = [(0.5, 0.5 + (rng.random() - 0.5) * 0.1) for _ in range(50)]
    out = paired_bootstrap(pairs)
    assert out["p_value"] > 0.05 and out["significant"] is False


def test_identical_runs_have_p_one():
    assert paired_bootstrap([(0.4, 0.4)] * 10)["p_value"] == 1.0


def test_too_few_pairs_report_an_error():
    assert "error" in paired_bootstrap([(1.0, 0.0)])


def test_fewer_than_one_resample_is_refused():
    import pytest

    pairs = [(0.0, 1.0)] * 5 + [(1.0, 1.0)] * 5
    for bad in (0, -5):
        with pytest.raises(ValueError, match="n_resamples"):
            paired_bootstrap(pairs, n_resamples=bad)
    assert 0.0 <= paired_bootstrap(pairs, n_resamples=1)["p_value"] <= 1.0


# -- confidence interval on delta (#43) ---------------------------------------
def _synthetic(rng, n, true_delta):
    """Paired scores whose per-pair difference is true_delta plus N(0, 0.3) noise."""
    out = []
    for _ in range(n):
        b = rng.gauss(0.5, 0.2)
        out.append((b, b + true_delta + rng.gauss(0.0, 0.3)))
    return out


def test_ci_brackets_delta_and_has_the_requested_level():
    rng = random.Random(3)
    out = paired_bootstrap(_synthetic(rng, 40, 0.2))
    lo, hi = out["ci"]
    assert out["ci_level"] == 0.95
    assert lo <= out["delta"] <= hi
    narrow = paired_bootstrap(_synthetic(random.Random(3), 40, 0.2), confidence=0.8)["ci"]
    assert lo <= narrow[0] <= narrow[1] <= hi  # same resamples, a lower level is nested inside


def test_ci_covers_the_true_delta_at_about_the_stated_rate():
    # 200 seeded experiments, n=30 pairs each. The percentile bootstrap covers slightly
    # under nominal at small n, so the band is [0.88, 0.99] for 95% and [0.72, 0.88] for 80%.
    rng = random.Random(11)
    true_delta = 0.15
    hits95 = hits80 = 0
    trials = 200
    for t in range(trials):
        pairs = _synthetic(rng, 30, true_delta)
        lo, hi = paired_bootstrap(pairs, n_resamples=400, seed=t)["ci"]
        hits95 += lo <= true_delta <= hi
        lo, hi = paired_bootstrap(pairs, n_resamples=400, seed=t, confidence=0.8)["ci"]
        hits80 += lo <= true_delta <= hi
    assert 0.88 <= hits95 / trials <= 0.99, hits95
    assert 0.72 <= hits80 / trials <= 0.88, hits80


def test_ci_excludes_zero_for_a_large_effect_and_brackets_zero_for_identical_runs():
    rng = random.Random(1)
    big = paired_bootstrap([(rng.random() * 0.2, 0.7 + rng.random() * 0.2) for _ in range(50)])
    assert big["ci"][0] > 0
    assert paired_bootstrap([(0.4, 0.4)] * 10)["ci"] == [0.0, 0.0]


def test_confidence_outside_zero_one_is_refused():
    import pytest

    for bad in (0.0, 1.0, 95, -0.5):
        with pytest.raises(ValueError, match="confidence"):
            paired_bootstrap([(0.0, 1.0)] * 5, confidence=bad)


def _run(run_id, values, metric="acc"):
    from auditkit.report import Prediction, RunResult, Stat

    preds = [Prediction(run_id=run_id, task="t", sample_id=str(i), prompt="", raw_output="",
                        parsed_answer="", expected="", correct=None, score=v,
                        metadata={"scores": [{"name": metric, "value": v}]})
             for i, v in enumerate(values)]
    stat = Stat(metric)
    for v in values:
        stat.add(v)
    return RunResult(run_id=run_id, fingerprint=run_id, stats={metric: stat}, predictions=preds,
                     headline={metric: stat.mean})


def test_callers_report_the_ci_on_their_own_delta_direction():
    from auditkit.comparison import RunComparison
    from auditkit.experiment import Experiment
    from auditkit.model_compare import CompareResult

    rng = random.Random(5)
    low = [rng.random() * 0.3 for _ in range(30)]
    high = [0.6 + rng.random() * 0.3 for _ in range(30)]
    a, b = _run("a", high), _run("b", low)

    # RunComparison: candidate - baseline, as paired_bootstrap returns it
    rc = RunComparison(b, a).significance("acc")
    assert rc["delta"] > 0 and 0 < rc["ci"][0] <= rc["delta"] <= rc["ci"][1]

    # CompareResult: delta = mean_a - mean_b; ci on that same difference
    cr = CompareResult(runs={"a": a, "b": b}, dataset_size=30, scorers=["acc"])
    for x, y in (("a", "b"), ("b", "a")):
        sig = cr.significance(x, y, "acc")
        lo, hi = sig["ci"]
        assert lo <= sig["delta"] <= hi
        assert (lo > 0) == (sig["delta"] > 0) and (hi < 0) == (sig["delta"] < 0)
    assert cr.significance("a", "b", "acc")["ci"] == [0.0 - v for v in reversed(cr.significance("b", "a", "acc")["ci"])]

    # Experiment: best run minus runner-up, positive
    exp = Experiment(name="ci")
    exp.add(b)
    exp.add(a)
    sig = exp.significance("acc", confidence=0.9)
    assert sig["baseline"] == "a" and sig["delta"] > 0
    assert 0 < sig["ci"][0] <= sig["delta"] <= sig["ci"][1] and sig["ci_level"] == 0.9


# -- n_resamples, seed, and floored p-value display (#54) ---------------------
def test_floored_p_value_flag_and_display():
    import pytest

    rng = random.Random(1)
    big = [(rng.random() * 0.2, 0.7 + rng.random() * 0.2) for _ in range(50)]
    out_1k = paired_bootstrap(big, n_resamples=1000)
    assert out_1k["n_resamples"] == 1000
    assert out_1k["p_value_floored"] is True
    assert out_1k["p_value_display"] == "p <= 1/1001"
    assert out_1k["p_value"] == pytest.approx(1 / 1001, abs=1e-6)

    out_5k = paired_bootstrap(big, n_resamples=5000)
    assert out_5k["n_resamples"] == 5000
    assert out_5k["p_value_floored"] is True
    assert out_5k["p_value_display"] == "p <= 1/5001"
    assert out_5k["p_value"] < 1 / 1001
    assert out_5k["p_value"] == pytest.approx(1 / 5001, abs=1e-6)

    identical = paired_bootstrap([(0.4, 0.4)] * 10, n_resamples=200)
    assert identical["n_resamples"] == 200
    assert identical["p_value_floored"] is False
    assert identical["p_value_display"] == f"p = {identical['p_value']}"


def test_run_comparison_and_compare_pass_n_resamples_and_seed():
    import pytest

    import auditkit as ak
    from auditkit.comparison import RunComparison

    rng = random.Random(7)
    low = [rng.random() * 0.2 for _ in range(40)]
    high = [0.7 + rng.random() * 0.2 for _ in range(40)]
    b, a = _run("b", low), _run("a", high)

    sig_5k = ak.compare(b, a).significance("acc", n_resamples=5000, seed=99)
    assert sig_5k["n_resamples"] == 5000
    assert sig_5k["p_value"] < 1 / 1001
    assert sig_5k["p_value_floored"] is True
    assert sig_5k["p_value_display"] == "p <= 1/5001"

    cmp_cfg = ak.compare(b, a, n_resamples=4000, seed=123)
    sig_cfg = cmp_cfg.significance("acc")
    assert sig_cfg["n_resamples"] == 4000
    assert sig_cfg["p_value_display"] == "p <= 1/4001"

    sig_override = cmp_cfg.significance("acc", n_resamples=200)
    assert sig_override["n_resamples"] == 200
    assert sig_override["p_value_display"] == "p <= 1/201"

    noise_b = _run("nb", [0.5] * 30)
    noise_a = _run("na", [0.5 + (rng.random() - 0.5) * 0.2 for _ in range(30)])
    s1 = RunComparison(noise_b, noise_a).significance("acc", n_resamples=200, seed=1)
    s2 = RunComparison(noise_b, noise_a).significance("acc", n_resamples=200, seed=2)
    s1_again = ak.compare(noise_b, noise_a, n_resamples=200, seed=1).significance("acc")
    assert s1 == s1_again
    assert s1["ci"] != s2["ci"]

    with pytest.raises(ValueError, match="n_resamples"):
        RunComparison(b, a, n_resamples=0)


def test_compare_result_and_experiment_pass_n_resamples_and_seed():
    from auditkit.experiment import Experiment
    from auditkit.model_compare import CompareResult

    rng = random.Random(5)
    low = [rng.random() * 0.2 for _ in range(40)]
    high = [0.7 + rng.random() * 0.2 for _ in range(40)]
    a, b = _run("a", high), _run("b", low)

    cr = CompareResult(runs={"a": a, "b": b}, dataset_size=40, scorers=["acc"])
    sig_cr = cr.significance("a", "b", "acc", n_resamples=5000, seed=7)
    assert sig_cr["n_resamples"] == 5000
    assert sig_cr["p_value"] < 1 / 1001
    assert sig_cr["p_value_floored"] is True
    assert sig_cr["p_value_display"] == "p <= 1/5001"
    assert "p <= 1/1001" in cr.summary()

    exp = Experiment(name="resamples")
    exp.add(b)
    exp.add(a)
    sig_exp = exp.significance("acc", n_resamples=5000, seed=7)
    assert sig_exp["n_resamples"] == 5000
    assert sig_exp["p_value"] < 1 / 1001
    assert sig_exp["p_value_floored"] is True
    assert sig_exp["p_value_display"] == "p <= 1/5001"
