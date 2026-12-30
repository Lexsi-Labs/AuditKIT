"""Concurrent ``lexsi_login`` calls must each log in with the ``sdk_access_token`` they were given and leave the
environment as found."""
from __future__ import annotations

import os
import sys
import threading
import time
import types

import auditkit as ak


def _install_slow_fake_sdk(monkeypatch, seen):
    class Project:
        project_name = "p"

    class Workspace:
        def project(self, name):
            return Project()

    class Organization:
        def workspace(self, name):
            return Workspace()

    class ApiClient:
        auth_token = "session"
        base_url = ""

        def get(self, uri):
            return {}

    class Lexsi:
        api_client = ApiClient()

        def login(self):
            time.sleep(0.2)  # a login is a network call: the other thread runs meanwhile
            seen.append(os.environ.get("SDK_ACCESS_TOKEN"))

        def organization(self, name):
            return Organization()

    module = types.ModuleType("lexsi_sdk")
    module.lexsi = Lexsi()
    monkeypatch.setitem(sys.modules, "lexsi_sdk", module)
    common = types.ModuleType("lexsi_sdk.common")
    uris = types.ModuleType("lexsi_sdk.common.xai_uris")
    uris.USER_ORGANIZATION_URI = "u"
    monkeypatch.setitem(sys.modules, "lexsi_sdk.common", common)
    monkeypatch.setitem(sys.modules, "lexsi_sdk.common.xai_uris", uris)


def test_concurrent_logins_each_see_their_own_sdk_access_token(monkeypatch):
    monkeypatch.delenv("SDK_ACCESS_TOKEN", raising=False)
    seen: list = []
    _install_slow_fake_sdk(monkeypatch, seen)
    threads = [threading.Thread(target=ak.lexsi_login, args=("O", "W", "P"), kwargs={"sdk_access_token": t})
               for t in ("alpha", "beta")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(map(str, seen)) == ["alpha", "beta"]
    assert "SDK_ACCESS_TOKEN" not in os.environ


def test_a_login_using_the_environment_fallback_is_not_handed_another_logins_value(monkeypatch):
    monkeypatch.setenv("SDK_ACCESS_TOKEN", "env-placeholder")
    seen: list = []
    _install_slow_fake_sdk(monkeypatch, seen)
    explicit = threading.Thread(target=ak.lexsi_login, args=("O", "W", "P"),
                                kwargs={"sdk_access_token": "explicit-placeholder"})
    fallback = threading.Thread(target=ak.lexsi_login, args=("O", "W", "P"))
    explicit.start()
    time.sleep(0.05)  # the explicit login is mid-call, with its value swapped into the environment
    fallback.start()
    explicit.join()
    fallback.join()
    assert sorted(map(str, seen)) == ["env-placeholder", "explicit-placeholder"]
    assert os.environ["SDK_ACCESS_TOKEN"] == "env-placeholder"
