"""A callable's default name is part of the run fingerprint and the cache key. Default arguments are how a loop
variable is bound (``def f(ps, ans=ans)``), so two bindings must not share one name: the second run would be served
the first run's cached result."""
from __future__ import annotations

import auditkit as ak
from auditkit import Sample
from auditkit.model import CallableModel, _default_callable_name


def _mk(ans):
    def f(prompts, ans=ans):
        return [ans for _ in prompts]
    return f


def test_a_default_argument_changes_the_name():
    assert _default_callable_name(_mk("a")) != _default_callable_name(_mk("b"))


def test_the_same_default_gives_the_same_name():
    assert _default_callable_name(_mk("a")) == _default_callable_name(_mk("a"))


def test_a_keyword_only_default_changes_the_name():
    def mk(ans):
        def f(prompts, *, ans=ans):
            return [ans for _ in prompts]
        return f
    assert _default_callable_name(mk("a")) != _default_callable_name(mk("b"))
    assert _default_callable_name(mk("a")) == _default_callable_name(mk("a"))


def test_an_unstable_default_does_not_make_the_name_vary():
    # a mutable default is skipped, as a mutable closure value is: it must not change the name between runs
    def mk():
        def f(prompts, log=[]):
            return list(prompts)
        return f
    assert _default_callable_name(mk()) == _default_callable_name(mk())


def test_two_models_bound_by_default_argument_do_not_share_a_cached_result(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    data = [Sample(input="q", target="a")]
    ra = ak.evaluate(data, model=CallableModel(_mk("a")))
    rb = ak.evaluate(data, model=CallableModel(_mk("b")))
    assert ra.headline["exact_match"] == 1.0
    assert rb.headline["exact_match"] == 0.0
    assert ra.fingerprint != rb.fingerprint


def test_scorers_bound_by_default_argument_do_not_share_a_cached_result(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    data = [Sample(input="q", target="a")]
    model = CallableModel(lambda ps: ["xx" for _ in ps], name="m")

    def sc(th):
        return ak.scorer(lambda s, o, th=th: float(len(o) >= th), direction=ak.Direction.MAXIMIZE, name="long")

    r1 = ak.evaluate(data, model=model, scorers=[sc(1)])
    r5 = ak.evaluate(data, model=model, scorers=[sc(5)])
    assert r1.headline["long"] == 1.0
    assert r5.headline["long"] == 0.0
