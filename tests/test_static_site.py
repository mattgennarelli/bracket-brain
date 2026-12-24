"""
The static site must serve exactly what the API serves, for every year.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fastapi.testclient import TestClient
import api
from scripts.build_static import build

client = TestClient(api.app)
YEARS = api._available_years()

ENDPOINTS = {
    "bracket/{y}.json": "/bracket/{y}",
    "actual/{y}.json": "/bracket/{y}/actual",
    "monte-carlo/{y}.json": "/bracket/{y}/monte-carlo?sims=10000",
    "scores/{y}.json": "/bracket/{y}/scores",
}


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("build") / "site"
    build(str(out), "https://api.example/")
    return out


def _load(site, rel):
    with open(site / "data" / rel) as f:
        return json.load(f)


@pytest.mark.parametrize("year", YEARS)
@pytest.mark.parametrize("rel", ENDPOINTS)
def test_static_file_matches_api(site, rel, year):
    api._static_artifact_cache.clear()
    r = client.get(ENDPOINTS[rel].format(y=year))
    assert r.status_code == 200
    assert _load(site, rel.format(y=year)) == r.json()


def test_benchmark_matches_api(site):
    assert _load(site, "benchmark.json") == client.get("/benchmark").json()


def test_health_matches_api(site):
    live = client.get("/health").json()
    static = _load(site, "health.json")
    assert static == {k: live[k] for k in static}


def test_page_is_the_api_page_plus_config(site):
    built = (site / "index.html").read_text()
    injected = '<script>window.BB_CONFIG = {"apiBase": "https://api.example", "staticData": true};</script>\n'
    assert built.count(injected) == 1
    assert built.replace(injected, "") == client.get("/").text
