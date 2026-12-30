"""Threads that share one ``hf:`` model must build its pipeline once."""
from __future__ import annotations

import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("torch")

from auditkit.model.hf_gen import HFGenModel  # noqa: E402


def test_concurrent_first_calls_load_the_pipeline_once(monkeypatch):
    loads = []

    def fake_pipeline(task, model=None, **kwargs):
        loads.append(model)
        time.sleep(0.2)  # a load takes a while: the other threads arrive meanwhile
        return SimpleNamespace(model=SimpleNamespace(generation_config=None), generation_config=None)

    fake_transformers = ModuleType("transformers")
    fake_transformers.pipeline = fake_pipeline
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    model = HFGenModel("some/model", device="cpu")
    threads = [threading.Thread(target=model._ensure_pipeline) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert loads == ["some/model"]
