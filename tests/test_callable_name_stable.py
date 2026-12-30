"""The default name of a ``CallableModel`` is part of the run fingerprint and the cache key, so it must be the same in
every process."""
from __future__ import annotations

import os
import subprocess
import sys

from auditkit.model import CallableModel

_SNIP = ("from auditkit.model import CallableModel;"
         "print(CallableModel(lambda ps: [p for p in ps]).name)")

_SNIP_SET = ("from auditkit.model import CallableModel;"
             "print(CallableModel(lambda ps: ['y' if p in {'alpha','beta','gamma','delta'} else 'n' for p in ps]).name)")


def _name(snippet: str, seed: str = "0") -> str:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    return subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True,
                          check=True, env=env).stdout.strip()


def test_default_name_is_stable_across_processes_with_nested_code():
    names = [_name(_SNIP) for _ in range(2)]
    assert names[0] and names[0] == names[1]


def test_default_name_is_stable_across_hash_seeds_with_a_set_literal():
    names = [_name(_SNIP_SET, seed) for seed in ("1", "2", "3")]
    assert names[0] and len(set(names)) == 1, names


def test_nested_comprehension_difference_changes_the_name():
    a = CallableModel(lambda ps: [p.upper() for p in ps]).name
    b = CallableModel(lambda ps: [p.lower() for p in ps]).name
    assert a != b
