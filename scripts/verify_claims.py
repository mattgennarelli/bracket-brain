#!/usr/bin/env python3
"""
Recompute the headline numbers from committed data. Read-only: writes nothing.

  python3 scripts/verify_claims.py             # uses the saved 10,000-sim odds
  python3 scripts/verify_claims.py --resim     # also re-runs the simulations
                                               # for the 2008-2025 config (slow)

Caveat that applies to every accuracy figure below: the team ratings are
end-of-season ratings, which include the tournament games being scored.
"""
import contextlib
import io
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT)

from engine import ModelConfig, load_bracket, run_monte_carlo, _normalize_team_for_match
from scripts.benchmark import score_efficiency_only, score_seed_only
from scripts.calibrate import build_game_pairs, load_all_teams, load_results, score_model

CONFIGS = {
    "deployed (trained on 2008-2026)": "calibrated_config.json",
    "earlier fit (final step 2008-2025)": "calibrated_config_holdout2026.json",
}


def config_from(name, **kwargs):
    config = ModelConfig(**kwargs)
    with open(os.path.join(DATA_DIR, name)) as f:
        for key, value in json.load(f).items():
            if hasattr(config, key):
                setattr(config, key, value)
    return config


def champion_rank(champion, probs):
    wanted = _normalize_team_for_match(champion)
    ordered = sorted(probs, key=lambda t: -probs[t])
    for i, team in enumerate(ordered, 1):
        if _normalize_team_for_match(team) == wanted:
            return i
    return None


def saved_odds(year):
    with open(os.path.join(DATA_DIR, f"monte_carlo_{year}.json")) as f:
        return json.load(f)


def resimulated_odds(year, config_name):
    random.seed(year)
    path = os.path.join(DATA_DIR, f"bracket_{year}.json")
    bracket, ff_matchups, order = load_bracket(path, data_dir=DATA_DIR, year=year)
    with contextlib.redirect_stdout(io.StringIO()):
        return run_monte_carlo(bracket, config=config_from(config_name), year=year,
                               quadrant_order=order, ff_matchups=ff_matchups)


def report_champions(label, odds_for, champions):
    ranks = {y: champion_rank(champions[y], odds_for(y)["champion_probs"]) for y in champions}
    hits = sum(1 for r in ranks.values() if r and r <= 3)
    misses = ", ".join(f"{y} {champions[y]} #{r}" for y, r in ranks.items() if not r or r > 3)
    print(f"  {label}: champion in top 3 in {hits}/{len(ranks)}   misses: {misses}")


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        games = load_results()
        pairs = build_game_pairs(games, load_all_teams())
    champions = {g["year"]: g["winner"] for g in games if g.get("round_name") == "Championship"}

    for first, last in ((2008, 2025), (2008, 2026)):
        subset = [p for p in pairs if first <= p[4] <= last]
        years = sorted({p[4] for p in subset})
        print(f"\n== {first}-{last}: {len(subset)} games, {len(years)} tournaments")
        rows = [("seed only", score_seed_only(subset)),
                ("efficiency only", score_efficiency_only(subset))]
        rows += [(label, score_model(subset, config_from(name))) for label, name in CONFIGS.items()]
        for label, m in rows:
            print(f"  {label:34s} Brier {m['brier_score']:.4f}   accuracy {m['accuracy']:.1%}")

    last_2025 = {y: c for y, c in champions.items() if y <= 2025}
    print("\n== Champion rank, 2008-2025")
    report_champions("saved odds, deployed config", saved_odds, last_2025)
    if "--resim" in sys.argv:
        for label, name in CONFIGS.items():
            report_champions(f"seeded re-run, {label}",
                             lambda y, n=name: resimulated_odds(y, n), last_2025)

    sims = {saved_odds(y)["num_simulations"] for y in champions}
    print(f"\n== Simulations per saved year: {sorted(sims)}; engine default: {ModelConfig().num_sims}")


if __name__ == "__main__":
    main()
