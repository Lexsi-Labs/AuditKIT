"""CLI seed wiring: --seed / --split-seed must not silently override
RunConfig/SplitConfig's own defaults with an unset-flag None.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from auditkit.cli import _build_eval_parser, _run_eval, main


def _parse(argv):
    return _build_eval_parser().parse_args(argv)


def test_no_seed_flags_leaves_runconfig_seed_none(monkeypatch, tmp_path):
    captured = {}

    def fake_evaluate(dataset, **kwargs):
        captured.update(kwargs)
        result = MagicMock()
        result.summary.return_value = "ok"
        return result

    monkeypatch.setattr("auditkit.cli.evaluate", fake_evaluate)
    csv = tmp_path / "d.csv"
    csv.write_text("input,target\nhi,hi\n")

    args = _parse(["--model", "echo", "--csv", str(csv)])
    _run_eval(args)

    assert captured["config"].seed is None


def test_seed_flag_reaches_runconfig(monkeypatch, tmp_path):
    captured = {}

    def fake_evaluate(dataset, **kwargs):
        captured.update(kwargs)
        result = MagicMock()
        result.summary.return_value = "ok"
        return result

    monkeypatch.setattr("auditkit.cli.evaluate", fake_evaluate)
    csv = tmp_path / "d.csv"
    csv.write_text("input,target\nhi,hi\n")

    args = _parse(["--model", "echo", "--csv", str(csv), "--seed", "7"])
    _run_eval(args)

    assert captured["config"].seed == 7


def test_split_strategy_without_split_seed_keeps_splitconfig_default_zero(monkeypatch, tmp_path):
    """--split-strategy without --split-seed used to pass seed=None straight
    into SplitConfig, silently overriding its own reproducibility-motivated
    seed=0 default (None draws fresh OS entropy every call, reshuffling
    differently each run)."""
    captured = {}

    def fake_evaluate(dataset, **kwargs):
        captured.update(kwargs)
        result = MagicMock()
        result.summary.return_value = "ok"
        return result

    monkeypatch.setattr("auditkit.cli.evaluate", fake_evaluate)
    csv = tmp_path / "d.csv"
    csv.write_text("input,target\nhi,hi\n")

    args = _parse(["--model", "echo", "--csv", str(csv), "--split-strategy", "random"])
    _run_eval(args)

    assert captured["config"].split.seed == 0


def test_split_seed_flag_reaches_splitconfig(monkeypatch, tmp_path):
    captured = {}

    def fake_evaluate(dataset, **kwargs):
        captured.update(kwargs)
        result = MagicMock()
        result.summary.return_value = "ok"
        return result

    monkeypatch.setattr("auditkit.cli.evaluate", fake_evaluate)
    csv = tmp_path / "d.csv"
    csv.write_text("input,target\nhi,hi\n")

    args = _parse(["--model", "echo", "--csv", str(csv), "--split-strategy", "random", "--split-seed", "99"])
    _run_eval(args)

    assert captured["config"].split.seed == 99


def _fake_mmlu(monkeypatch):
    """Stand in for ``datasets`` and record the config MMLU is loaded with."""
    import sys
    import types

    calls = []

    def load_dataset(path, name=None, split=None):
        calls.append((path, name, split))
        return [{"question": "2+2=", "choices": ["3", "4"], "answer": 1}]

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    return calls


def test_eval_subject_reaches_the_mmlu_scenario(monkeypatch, capsys):
    calls = _fake_mmlu(monkeypatch)
    main(["eval", "--dataset", "mmlu", "--subject", "abstract_algebra", "--model", "echo"])
    assert calls and set(calls) == {("cais/mmlu", "abstract_algebra", "test")}


def test_eval_mmlu_without_subject_loads_all(monkeypatch):
    calls = _fake_mmlu(monkeypatch)
    main(["eval", "--dataset", "mmlu", "--model", "echo"])
    assert calls and {c[1] for c in calls} == {"all"}


def test_eval_subject_with_another_dataset_is_an_error(capsys):
    with pytest.raises(SystemExit) as e:
        main(["eval", "--dataset", "gsm8k", "--subject", "x", "--model", "echo"])
    assert e.value.code == 2 and "--subject" in capsys.readouterr().err
