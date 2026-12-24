"""The Vercel deploy: same-origin static build and the serverless function."""
import json
import os
import sys

import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import api
from scripts import build_static

client = TestClient(api.app)


def _read(path):
    with open(os.path.join(ROOT, path)) as f:
        return f.read()


@pytest.fixture
def serverless(monkeypatch):
    monkeypatch.setattr(api, "SERVERLESS", True)
    api._rate_limit_store.clear()
    api._cache.clear()
    yield
    api._rate_limit_store.clear()


def test_default_build_calls_its_own_domain(tmp_path):
    assert build_static.DEFAULT_API_BASE == ""
    build_static.build(str(tmp_path / "site"))
    page = (tmp_path / "site" / "index.html").read_text()
    assert '"apiBase": "", "staticData": true' in page
    assert "onrender.com" not in page


def test_injury_writes_refused_even_with_a_token(serverless, monkeypatch):
    monkeypatch.setenv("INJURY_ADMIN_TOKEN", "s3cret")
    response = client.post(
        "/injuries/2026/update?team=Duke&player=Nobody&status=out",
        headers={"Authorization": "Bearer s3cret"},
    )
    assert response.status_code == 503


def test_rate_limit_ignores_spoofable_header(serverless, monkeypatch):
    monkeypatch.setitem(api._RATE_LIMITS, "matchup", 1)
    url = "/analyze?team_a=Duke&team_b=Houston"

    def get(forwarded, spoofed):
        headers = {"x-forwarded-for": forwarded, "cf-connecting-ip": spoofed}
        return client.get(url, headers=headers).status_code

    assert get("203.0.113.1", "198.51.100.1") == 200
    assert get("203.0.113.1", "198.51.100.2") == 429
    assert get("203.0.113.2", "198.51.100.1") == 200


def test_function_requirements_are_a_pinned_subset():
    def pins(path):
        return {l.strip() for l in _read(path).splitlines() if l.strip() and not l.startswith("#")}

    assert pins("api/requirements.txt") <= pins("requirements.txt")
    assert [p.split("=")[0] for p in pins("api/requirements.txt")] == ["fastapi"]


def test_vercel_config_within_schema_limit():
    config = json.loads(_read("vercel.json"))
    assert len(config["functions"]["api/index.py"]["excludeFiles"]) <= 256
