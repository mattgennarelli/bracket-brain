"""
Shape recorded results into the /bracket/{year}/scores response.

Stdlib only: shared by api.py and scripts/build_static.py so the static site
and the live API cannot drift apart.
"""


def scores_from_results(results_games: list) -> dict:
    """Every game keyed in both team orders. No network, no name resolution."""
    result = {"scores": {}}
    for game in results_games:
        team_a, team_b = game.get("team_a"), game.get("team_b")
        if not team_a or not team_b:
            continue
        try:
            round_of = int(game.get("round"))
        except (TypeError, ValueError):
            continue
        rec = {
            "team_a": team_a, "team_b": team_b,
            "score_a": game.get("score_a"), "score_b": game.get("score_b"),
            "scheduled_at": None, "completed": True,
            "status_detail": "Final", "display_clock": "", "period": 0,
            "round_of": round_of,
        }
        result["scores"][f"{team_a}|{team_b}"] = rec
        result["scores"][f"{team_b}|{team_a}"] = {
            **rec, "team_a": team_b, "team_b": team_a,
            "score_a": game.get("score_b"), "score_b": game.get("score_a"),
        }
    return result
