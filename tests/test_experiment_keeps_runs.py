"""``evaluate(..., experiment_name=...)`` adds its run to the stored experiment; it does not replace the experiment."""
from __future__ import annotations

import auditkit as ak
from auditkit import Sample
from auditkit.model import CallableModel

DATA = [Sample(input="q1", target="a"), Sample(input="q2", target="a")]


def _eval(name, answer, experiment="exp1"):
    return ak.evaluate(DATA, model=CallableModel(lambda ps, a=answer: [a] * len(ps), name=name),
                       experiment_name=experiment, cache=False)


def test_two_runs_under_one_experiment_name_are_both_stored(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    r1, r2 = _eval("m1", "a"), _eval("m2", "b")
    exp = ak.ExperimentDB().load("exp1")
    assert [r.run_id for r in exp.runs] == [r1.run_id, r2.run_id]
    assert len(exp.leaderboard()) == 2


def test_the_same_run_again_replaces_its_record(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    _eval("m1", "a")
    r2 = _eval("m2", "b")
    again = _eval("m1", "a")
    exp = ak.ExperimentDB().load("exp1")
    assert [r.run_id for r in exp.runs] == [r2.run_id, again.run_id]


def test_other_experiments_are_untouched(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    _eval("m1", "a", experiment="one")
    _eval("m2", "b", experiment="two")
    db = ak.ExperimentDB()
    assert len(db.load("one").runs) == 1 and len(db.load("two").runs) == 1


def test_an_unreadable_saved_experiment_does_not_lose_the_new_run(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    db = ak.ExperimentDB()
    db._path("exp1").write_text("{not json")
    r = _eval("m1", "a")
    assert [x.run_id for x in db.load("exp1").runs] == [r.run_id]
