"""
Write protection, removed debug route, input bounds, rate limits and CORS.
"""
import json
import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fastapi.testclient import TestClient
import api

client = TestClient(api.app)

UPDATE = "/injuries/2026/update?team=Duke&player=Test+Player&status=out"


@pytest.fixture(autouse=True)
def isolated_state():
    api._rate_limit_store.clear()
    yield
    api._rate_limit_store.clear()


@pytest.fixture
def temp_data(tmp_path, monkeypatch):
    """Point the API at a throwaway data dir so no test can touch real data."""
    shutil.copy(os.path.join(ROOT, "data", "bracket_2026.json"), tmp_path)
    (tmp_path / "injuries_2026.json").write_text("{}")
    (tmp_path / "torvik_2026.json").write_text("[]")
    monkeypatch.setattr(api, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(api, "build_merged_teams", lambda *a, **k: None)
    return tmp_path


def _stored(temp_data):
    return json.loads((temp_data / "injuries_2026.json").read_text())


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer anything"}])
def test_injury_writes_refused_when_secret_unset(temp_data, monkeypatch, headers):
    monkeypatch.delenv("INJURY_ADMIN_TOKEN", raising=False)
    r = client.post(UPDATE, headers=headers)
    assert r.status_code == 503
    assert _stored(temp_data) == {}


def test_injury_writes_refused_when_secret_blank(temp_data, monkeypatch):
    monkeypatch.setenv("INJURY_ADMIN_TOKEN", "   ")
    r = client.post(UPDATE, headers={"Authorization": "Bearer "})
    assert r.status_code == 503
    assert _stored(temp_data) == {}


@pytest.mark.parametrize("headers", [
    {},
    {"Authorization": "Bearer wrong"},
    {"Authorization": "s3cret"},
    {"Authorization": "Basic s3cret"},
    {"Authorization": "Bearer s3cre\u00e9".encode("latin-1")},
])
def test_injury_writes_require_correct_token(temp_data, monkeypatch, headers):
    monkeypatch.setenv("INJURY_ADMIN_TOKEN", "s3cret")
    r = client.post(UPDATE, headers=headers)
    assert r.status_code == 401
    assert _stored(temp_data) == {}


def test_injury_write_with_token(temp_data, monkeypatch):
    monkeypatch.setenv("INJURY_ADMIN_TOKEN", "s3cret")
    r = client.post(UPDATE, headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 200
    assert _stored(temp_data)["Duke"]["injuries"][0]["player"] == "Test Player"


def test_injury_write_rejects_bad_status_and_unknown_year(temp_data, monkeypatch):
    monkeypatch.setenv("INJURY_ADMIN_TOKEN", "s3cret")
    auth = {"Authorization": "Bearer s3cret"}
    bad = client.post("/injuries/2026/update?team=Duke&player=X&status=<script>", headers=auth)
    assert bad.status_code == 422
    missing = client.post("/injuries/1234/update?team=Duke&player=X&status=out", headers=auth)
    assert missing.status_code == 404
    assert not (temp_data / "injuries_1234.json").exists()


def test_injury_write_refused_without_ratings_file(temp_data, monkeypatch):
    monkeypatch.setenv("INJURY_ADMIN_TOKEN", "s3cret")
    (temp_data / "torvik_2026.json").unlink()
    r = client.post(UPDATE, headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 503
    assert _stored(temp_data) == {}


def test_injury_rebuild_exit_is_reported(temp_data, monkeypatch):
    def exits(*args, **kwargs):
        raise SystemExit(1)

    monkeypatch.setenv("INJURY_ADMIN_TOKEN", "s3cret")
    monkeypatch.setattr(api, "build_merged_teams", exits)
    r = client.post(UPDATE, headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 500
    assert "rebuild failed" in r.json()["detail"]


def test_debug_route_removed():
    assert client.get("/debug/picks-sample").status_code == 404


def test_only_one_write_route():
    """Any new non-GET route must be reviewed for auth and limits."""
    writes = sorted(
        (route.path, m)
        for route in api.app.routes
        for m in getattr(route, "methods", set()) - {"GET", "HEAD"}
    )
    assert writes == [
        ("/bracket/{year}/simulate", "POST"),  # computes, writes nothing
        ("/injuries/{year}/update", "POST"),   # admin only
        ("/predict", "POST"),                  # computes, writes nothing
    ]


def test_monte_carlo_cannot_exceed_page_load_size():
    assert client.get("/bracket/2026/monte-carlo?sims=10001").status_code == 422


@pytest.mark.parametrize("body", [
    {"upset_aggression": 5},
    {"locked_picks": {str(i): "x" for i in range(101)}},
])
def test_simulate_input_bounds(body):
    assert client.post("/bracket/2026/simulate", json=body).status_code == 422


@pytest.mark.parametrize("method,path,bucket", [
    ("get", "/bracket/2026?live=true", "simulate"),
    ("post", "/bracket/2026/simulate", "simulate"),
    ("get", "/analyze?team_a=Duke&team_b=Houston", "matchup"),
    ("post", "/predict", "matchup"),
    ("get", "/bracket/2026/monte-carlo?sims=100", "monte_carlo"),
])
def test_compute_endpoints_are_rate_limited(monkeypatch, method, path, bucket):
    monkeypatch.setitem(api._RATE_LIMITS, bucket, 0)
    api._cache.clear()
    kwargs = {}
    if path == "/predict":
        kwargs["json"] = {"team_a": "Duke", "team_b": "Houston"}
    elif method == "post":
        kwargs["json"] = {}
    assert getattr(client, method)(path, **kwargs).status_code == 429


def test_precomputed_page_load_is_not_rate_limited(monkeypatch):
    monkeypatch.setitem(api._RATE_LIMITS, "simulate", 0)
    monkeypatch.setitem(api._RATE_LIMITS, "monte_carlo", 0)
    assert client.get("/bracket/2025").status_code == 200
    assert client.get("/bracket/2025/monte-carlo?sims=10000").status_code == 200


def test_rate_limit_is_per_visitor(monkeypatch):
    monkeypatch.setitem(api._RATE_LIMITS, "matchup", 1)
    url = "/analyze?team_a=Duke&team_b=Houston"
    a, b = {"cf-connecting-ip": "203.0.113.1"}, {"cf-connecting-ip": "203.0.113.2"}
    assert client.get(url, headers=a).status_code != 429
    assert client.get(url, headers=a).status_code == 429
    assert client.get(url, headers=b).status_code != 429


@pytest.mark.parametrize("overrides", ["[1,2]", "5", '{"Duke|X": 7}', "not json"])
def test_analyze_tolerates_malformed_overrides(overrides):
    r = client.get("/analyze", params={"team_a": "Duke", "team_b": "Houston", "injury_overrides": overrides})
    assert r.status_code == 200


def test_cors_allows_site_and_rejects_others():
    ok = client.get("/health", headers={"Origin": "https://bracketbrain.matthewgennarelli.com"})
    assert ok.headers["access-control-allow-origin"] == "https://bracketbrain.matthewgennarelli.com"
    bad = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_cors_never_wildcard(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "*, https://preview.example/ ")
    origins = api._allowed_origins()
    assert "*" not in origins
    assert "https://preview.example" in origins
    assert "https://bracketbrain.matthewgennarelli.com" in origins
