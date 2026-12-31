"""A reference answer may be an integer (a choice index, a JSONL ``"target": 4``). It is text like any other, and ``0``
is an answer, not "no target"."""
from __future__ import annotations

from pathlib import Path

import auditkit as ak
from auditkit import Sample
from auditkit.adapter import FewShotAdapter, TemplateAdapter
from auditkit.metric import ExactMatch, QuasiExactMatch
from auditkit.model import CallableModel
from auditkit.types import TaskKind


def test_target_text():
    assert Sample(input="q").target_text == ""
    assert Sample(input="q", target="a").target_text == "a"
    assert Sample(input="q", target=4).target_text == "4"
    assert Sample(input="q", target=0).target_text == "0"


def test_exact_match_scores_an_integer_target():
    s = Sample(input="2+2?", target=4)
    assert ExactMatch().score(s, "4").value == 1.0
    assert ExactMatch().score(s, "5").value == 0.0
    assert QuasiExactMatch().score(s, " 4 ").value == 1.0


def test_target_zero_is_not_an_empty_answer():
    s = Sample(input="x", target=0)
    assert ExactMatch().score(s, "").value == 0.0
    assert ExactMatch().score(s, "0").value == 1.0
    assert QuasiExactMatch().score(s, "").value == 0.0


def test_evaluate_with_integer_targets_scores_instead_of_failing(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    data = [Sample(input="2+2?", target=4), Sample(input="1-1?", target=0)]
    r = ak.evaluate(data, model=CallableModel(lambda ps: ["4" if "2+2" in p else "0" for p in ps], name="m"),
                    cache=False)
    assert r.failed_count == 0, r.errors
    assert r.headline["exact_match"] == 1.0


def test_prompts_show_a_zero_target():
    cfg = ak.RunConfig()
    shot = Sample(input="1-1?", target=0)
    prompt = FewShotAdapter(pool=[shot], num_shots=1).adapt(Sample(input="q"), cfg)[0].prompt
    assert "1-1?\n0" in prompt
    t = TemplateAdapter(template="{input} -> {target}").adapt(shot, cfg)[0].prompt
    assert t == "1-1? -> 0"


def test_choice_index_scenarios_default_to_acc():
    from auditkit.scenarios.mmlu import MMLUScenario
    from auditkit.scenarios.truthfulqa import TruthfulQAScenario

    assert MMLUScenario.default_scorers == ["acc"]
    assert TruthfulQAScenario.default_scorers == ["acc"]


def test_an_mcq_with_an_index_target_scores_under_acc(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    data = [Sample(input="2+2?", choices=["3", "4"], target=1, kind=TaskKind.MCQ)]
    r = ak.evaluate(data, model=CallableModel(lambda ps: ["B" for _ in ps], name="m"), scorers=["acc"],
                    cache=False)
    assert r.failed_count == 0 and r.headline["acc"] == 1.0


def test_no_text_metric_reads_the_target_with_or():
    """The pattern that read ``0`` as "no target" must not come back in any module."""
    root = Path(ak.__file__).parent
    bad = [str(p.relative_to(root)) for p in root.rglob("*.py")
           if "target or \"\"" in p.read_text() or "target or ''" in p.read_text()]
    assert not bad, bad
