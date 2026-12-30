"""An extractor that matched none of a run's outputs is recorded, not left to read as a real 0.0."""

from __future__ import annotations

import pytest

import auditkit as ak
from auditkit.annotator import RegexAnnotator


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))


def _answered(n=2):
    return [ak.Sample(id=str(i), input="q", target="4", actual_output="ANSWER: 4") for i in range(n)]


def test_an_extractor_that_never_matched_is_recorded():
    broken = ak.evaluate(_answered(), model="precomputed", scorers="exact_match",
                         annotators=[RegexAnnotator(r"FINAL: (\d+)", group=1)], extract_with="regex")
    assert broken.headline["exact_match"] == 0.0
    assert [e["annotator"] for e in broken.errors] == ["regex"]          
    assert "matched none of 2" in broken.errors[0]["error"]


def test_a_working_extractor_records_no_error():
    working = ak.evaluate(_answered(), model="precomputed", scorers="exact_match",
                          annotators=[RegexAnnotator(r"ANSWER: (\d+)", group=1)], extract_with="regex")
    assert working.headline["exact_match"] == 1.0 and working.errors == []


def test_one_matching_output_is_enough():
    samples = _answered() + [ak.Sample(id="x", input="q", target="4", actual_output="no answer here")]
    r = ak.evaluate(samples, model="precomputed", scorers="exact_match",
                    annotators=[RegexAnnotator(r"ANSWER: (\d+)", group=1)], extract_with="regex")
    assert r.errors == []
