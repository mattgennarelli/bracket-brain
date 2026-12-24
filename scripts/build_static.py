#!/usr/bin/env python3
"""
Build the static version of the site into site/ (deployed to Vercel).

The page and every read-only response come from files; only interactive
features call the API, on the same domain (api/index.py on Vercel). Stdlib
only, so the build needs no pip install.

  python3 scripts/build_static.py
  BB_API_BASE=http://localhost:8000 python3 scripts/build_static.py
"""
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT)

from scripts.scores_format import scores_from_results

DEFAULT_API_BASE = ""  # same origin


def _read(name):
    with open(os.path.join(DATA_DIR, name)) as f:
        return json.load(f)


def _write(out_dir, rel, data):
    path = os.path.join(out_dir, "data", rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"), ensure_ascii=False)


def _exists(name):
    return os.path.isfile(os.path.join(DATA_DIR, name))


def build(out_dir, api_base=DEFAULT_API_BASE):
    years = sorted(
        int(m.group(1))
        for name in os.listdir(DATA_DIR)
        if (m := re.match(r"bracket_(\d{4})\.json$", name))
    )
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)

    for year in years:
        for source, target in (
            (f"bracket_picks_{year}.json", f"bracket/{year}.json"),
            (f"bracket_actual_{year}.json", f"actual/{year}.json"),
            (f"monte_carlo_{year}.json", f"monte-carlo/{year}.json"),
        ):
            if _exists(source):
                _write(out_dir, target, _read(source))
        if _exists(f"results_{year}.json"):
            results = _read(f"results_{year}.json")
            games = results.get("games", []) if isinstance(results, dict) else results
            # Partial years are served live by the API instead.
            if len(games) >= 63:
                _write(out_dir, f"scores/{year}.json", scores_from_results(games))

    if _exists("benchmark_results.json"):
        _write(out_dir, "benchmark.json", {**_read("benchmark_results.json"), "available": True})

    current = years[-1]
    updated = None
    merged = os.path.join(DATA_DIR, f"teams_merged_{current}.json")
    if os.path.isfile(merged):
        updated = datetime.fromtimestamp(os.path.getmtime(merged), tz=timezone.utc).isoformat()
    _write(out_dir, "health.json", {
        "status": "ok",
        "available_years": years,
        "current_year": current,
        "data_updated_at": updated,
    })

    with open(os.path.join(ROOT, "web", "index.html")) as f:
        page = f.read()
    marker = "<script>\n// Served by the FastAPI app"
    if page.count(marker) != 1:
        raise SystemExit("web/index.html: config insertion point not found")
    config = json.dumps({"apiBase": api_base.rstrip("/"), "staticData": True}).replace("<", "\\u003c")
    page = page.replace(marker, f"<script>window.BB_CONFIG = {config};</script>\n{marker}")
    with open(os.path.join(out_dir, "index.html"), "w") as f:
        f.write(page)
    return years


if __name__ == "__main__":
    out = os.path.join(ROOT, "site")
    built = build(out, os.environ.get("BB_API_BASE") or DEFAULT_API_BASE)
    print(f"Built static site for {len(built)} years ({built[0]}-{built[-1]}) into {out}")
