"""
Fetch all data sources and merge into a single teams file for the bracket.
  - Torvik: required (run fetch_torvik.py)
  - KenPom: optional (run fetch_kenpom.py if you have a subscription)
  - Evan Miya: optional (place data/evanmiya_YYYY.csv or run fetch_evanmiya.py)
  - Conf tourney: optional (run fetch_conf_tourney.py or use --fetch-conf-tourney to auto-scrape)
  - Injuries: optional (data/injuries_YYYY.csv or --fetch-injuries; auto-runs if CSV newer than JSON)
Output: data/teams_merged_YYYY.json — one record per team with adj_o, adj_d, adj_tempo, barthag, luck (if any), star_score (if any).
"""
import json
from datetime import date
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

sys.path.insert(0, ROOT)
from engine import _normalize_team_for_match, calc_injury_penalty, DEFAULT_CONFIG


def normalize_team(name):
    if not name or not isinstance(name, str):
        return ""
    return " ".join(name.strip().split())


def load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_torvik(year):
    path = os.path.join(DATA_DIR, f"torvik_{year}.json")
    data = load_json(path)
    if not data:
        return {}
    return {normalize_team(r["team"]): r for r in data if r.get("team")}


def load_kenpom(year):
    path = os.path.join(DATA_DIR, f"kenpom_{year}.csv")
    if not os.path.isfile(path):
        return {}
    import csv
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            team = normalize_team(row.get("team", row.get("Team", "")))
            if not team:
                continue
            try:
                luck = float(row.get("luck", 0) or 0)
            except (TypeError, ValueError):
                luck = 0
            # KenPom efficiency/tempo (if present) kept separate from Torvik
            def _num(key, default):
                try:
                    return float(row.get(key, default) or default)
                except (TypeError, ValueError):
                    return default
            kp_adj_o = _num("kp_adj_o", 0.0)
            kp_adj_d = _num("kp_adj_d", 0.0)
            kp_adj_tempo = _num("kp_adj_tempo", 0.0)
            out[team] = {
                "luck": luck,
                "kp_adj_o": kp_adj_o,
                "kp_adj_d": kp_adj_d,
                "kp_adj_tempo": kp_adj_tempo,
            }
    return out


def load_evanmiya(year):
    path = os.path.join(DATA_DIR, f"evanmiya_{year}.json")
    data = load_json(path)
    if not data:
        return {}
    _EM_FIELDS = (
        # Team BPR ratings
        "em_obpr", "em_dbpr", "em_bpr",
        # Adjustment signals
        "em_opponent_adjust", "em_pace_adjust",
        # Rankings
        "em_off_rank", "em_def_rank", "em_tempo_rank", "em_home_rank",
        # Tempo
        "em_tempo",
        # Scoring-burst / runs
        "em_runs_per_game", "em_runs_conceded", "em_runs_margin",
        # Player depth
        "top_player", "top_player_bpr",
        "em_top5_bpr", "em_star_concentration", "em_poss_weighted_bpr", "em_depth_score",
        "em_big_bpr", "em_guard_bpr", "em_creator_count",
        # EvanMiya efficiency on Torvik scale (from player CSV context)
        "em_adj_o", "em_adj_d",
        # Legacy fields (kept for backwards compat)
        "em_o_rate", "em_d_rate", "em_rel_rating", "em_roster_rank",
        # Conf rating (if present)
        "conf_rating",
    )
    out = {}
    for r in data:
        team = normalize_team(r.get("team", ""))
        if not team:
            continue
        entry = {"star_score": r.get("star_score", 0.5)}
        for k in _EM_FIELDS:
            if r.get(k) is not None:
                entry[k] = r[k]
        out[team] = entry
    return out


def load_coaches(year):
    """Load optional coaches_YYYY.csv -> dict team -> coach metadata."""
    path = os.path.join(DATA_DIR, f"coaches_{year}.csv")
    if not os.path.isfile(path):
        return {}
    import csv
    out = {}
    numeric_fields = (
        "career_ncaa_pre",
        "career_s16_pre",
        "career_ff_pre",
        "career_titles_pre",
        "school_ncaa_pre",
        "school_s16_pre",
        "school_ff_pre",
        "school_titles_pre",
        "coach_resume_points_pre",
        "coach_tourney_score",
    )
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            team = normalize_team(row.get("team") or row.get("Team") or row.get("school") or row.get("School"))
            coach = (row.get("coach") or row.get("Coach") or "").strip()
            if team and coach:
                entry = {"coach": coach}
                source = (row.get("source") or row.get("Source") or "").strip()
                if source:
                    entry["coach_source"] = source
                for field in numeric_fields:
                    raw = row.get(field)
                    if raw in (None, ""):
                        continue
                    try:
                        entry[field] = float(raw)
                    except (TypeError, ValueError):
                        continue
                out[team] = entry
    return out


def load_injuries(year):
    """Load injury data from fetch_injuries.py output. Returns dict team -> list of injury dicts."""
    path = os.path.join(DATA_DIR, f"injuries_{year}.json")
    if not os.path.isfile(path):
        return {}
    data = load_json(path)
    if not isinstance(data, dict):
        return {}
    return data


def load_existing_rosters(year):
    """Load roster snapshots from an existing merged teams file.

    This preserves player-level roster context across incremental injury rebuilds,
    even when the current injuries feed only contains explicit injury rows.
    """
    path = os.path.join(DATA_DIR, f"teams_merged_{year}.json")
    data = load_json(path)
    if not isinstance(data, list):
        return {}
    out = {}
    for row in data:
        team = normalize_team(row.get("team", ""))
        roster = row.get("roster", [])
        if team and roster:
            out[team] = roster
    return out


def merge_coaches(merged, coaches_data):
    """Overlay coach names onto merged teams so coach_tourney_score can vary."""
    if not coaches_data:
        return
    merged_keys = set(merged.keys())
    for team_name, coach_data in coaches_data.items():
        key = _find_torvik_key(team_name, merged_keys) or normalize_team(team_name)
        if key in merged and coach_data:
            merged[key]["coach"] = coach_data.get("coach", "")
            for field, value in coach_data.items():
                if field == "coach":
                    continue
                merged[key][field] = value


def merge_existing_rosters(merged, roster_data):
    """Seed merged teams with prior roster context before injury overlay."""
    if not roster_data:
        return 0
    merged_keys = set(merged.keys())
    restored = 0
    for team_name, roster in roster_data.items():
        key = _find_torvik_key(team_name, merged_keys) or normalize_team(team_name)
        if key in merged and roster and not merged[key].get("roster"):
            merged[key]["roster"] = roster
            restored += 1
    return restored


def merge_injuries(merged, injuries_data):
    """Overlay injuries onto merged teams. Matches by normalized team name.
    Handles both old format {team: [list]} and new format {team: {"injuries": [...], "roster": [...]}}.
    Precomputes injury_impact for engine efficiency."""
    if not injuries_data:
        return
    merged_keys = set(merged.keys())
    for team_name, val in injuries_data.items():
        key = _find_torvik_key(team_name, merged_keys) or normalize_team(team_name)
        if key not in merged:
            continue
        # Normalise old list format
        if isinstance(val, list):
            inj_list, roster = val, []
        else:
            inj_list = val.get("injuries", [])
            roster = val.get("roster", [])
        existing_inj = merged[key].get("injuries", [])
        # Prefer non-empty over empty when multiple keys map to same team (e.g. UCLA vs UCLA Bruins)
        if inj_list or not existing_inj:
            # Deduplicate: merge by normalized player name (e.g. "Mikel Brown" vs "Mikel Brown Jr.")
            combined = list(existing_inj) + list(inj_list)
            seen = {}
            for inj in combined:
                # Normalize: strip Jr./Sr./III, lowercase
                pname = inj.get("player", "").lower().strip()
                for suffix in (" jr.", " jr", " sr.", " sr", " ii", " iii", " iv"):
                    if pname.endswith(suffix):
                        pname = pname[:-len(suffix)].strip()
                # Keep the entry with higher BPR data (more complete)
                if pname not in seen or (inj.get("bpr", 0) > seen[pname].get("bpr", 0)):
                    seen[pname] = inj
            merged[key]["injuries"] = list(seen.values())
        if roster or not merged[key].get("roster"):
            merged[key]["roster"] = roster
        # Enrich injury BPR/poss from roster when ESPN used fallback values
        team_roster = merged[key].get("roster", [])
        if team_roster:
            roster_lookup = {r["player"].lower(): r for r in team_roster}
            team_bpr_total = max(sum(r["bpr"] for r in team_roster if r["bpr"] > 0), 1.0)
            for inj in merged[key].get("injuries", []):
                if inj.get("bpr", 0) <= 1.0 and inj.get("poss", 0) == 0:
                    pname = inj["player"].lower()
                    match = roster_lookup.get(pname)
                    if not match:
                        last = pname.split()[-1] if pname else ""
                        for rname, rdata in roster_lookup.items():
                            if last and last in rname:
                                match = rdata
                                break
                    if match:
                        inj["bpr"] = match["bpr"]
                        inj["poss"] = match["poss"]
                        inj["bpr_share"] = round(max(match["bpr"], 0) / team_bpr_total, 4)
        merged[key].pop("injury_impact", None)
        merged[key]["injury_impact"] = calc_injury_penalty(merged[key], DEFAULT_CONFIG)


def load_momentum(year):
    """Load momentum data from compute_momentum.py output. Returns dict team -> {momentum, ...}."""
    path = os.path.join(DATA_DIR, f"momentum_{year}.json")
    if not os.path.isfile(path):
        return {}
    data = load_json(path)
    if not isinstance(data, dict):
        return {}
    return data


def merge_momentum(merged, momentum_data):
    """Overlay momentum onto merged teams. Matches by normalized team name."""
    if not momentum_data:
        return
    merged_keys = set(merged.keys())
    for team_name, mom in momentum_data.items():
        key = _find_torvik_key(team_name, merged_keys) or normalize_team(team_name)
        if key in merged and isinstance(mom, dict):
            merged[key]["momentum"] = mom.get("momentum", 0)
            if mom.get("adj_o_recent") is not None:
                merged[key]["adj_o_recent"] = mom["adj_o_recent"]
            if mom.get("adj_d_recent") is not None:
                merged[key]["adj_d_recent"] = mom["adj_d_recent"]


CONF_TOURNEY_MOMENTUM = {
    "champion": 1.0,
    "finalist": 0.7,
    "semifinal": 0.4,
    "quarterfinal": 0.2,
    "early": 0.0,
}


def load_conf_tourney(year):
    """Load conf tourney results from fetch_conf_tourney.py output. Returns dict team -> result."""
    path = os.path.join(DATA_DIR, f"conf_tourney_{year}.json")
    if not os.path.isfile(path):
        return {}
    data = load_json(path)
    if not isinstance(data, dict):
        return {}
    teams = data.get("teams", {})
    return {k: v for k, v in teams.items() if not str(k).startswith("_") and isinstance(v, str)}


def merge_conf_tourney_momentum(merged, conf_data):
    """Overlay conf tourney momentum onto merged teams. Matches by normalized team name."""
    if not conf_data:
        return
    merged_keys = set(merged.keys())
    for team_name, result in conf_data.items():
        key = _find_torvik_key(team_name, merged_keys) or normalize_team(team_name)
        if key in merged:
            momentum = CONF_TOURNEY_MOMENTUM.get(result.strip().lower(), 0.0)
            merged[key]["conf_tourney_momentum"] = momentum


def _find_torvik_key(team_name, torvik_keys):
    """Find the Torvik key that matches this team (handles 'Michigan State' vs 'Michigan St.' etc)."""
    norm = _normalize_team_for_match(team_name)
    if not norm:
        return None
    if team_name in torvik_keys:
        return team_name
    for k in torvik_keys:
        if _normalize_team_for_match(k) == norm:
            return k
    # Also try with "state" <-> "st" equivalence (ESPN uses "State", Torvik uses "St.")
    import re as _re
    norm_st = _re.sub(r'\bstate\b', 'st', norm)
    if norm_st != norm:
        for k in torvik_keys:
            if _normalize_team_for_match(k) == norm_st:
                return k
    # Try stripping common mascot suffixes before falling back to prefix match
    _MASCOTS = [
        "blue devils", "tar heels", "wildcats", "crimson tide", "tigers",
        "bulldogs", "huskies", "hoosiers", "spartans", "wolverines",
        "fighting irish", "bears", "cougars", "aggies", "volunteers",
        "razorbacks", "rebels", "gamecocks", "commodores", "jayhawks",
        "longhorns", "sooners", "mountaineers", "seminoles", "hurricanes",
        "gators", "cardinals", "hoyas", "friars", "musketeers", "pirates",
        "red storm", "golden eagles", "flyers", "bonnies", "billikens",
        "gaels", "zags", "antelopes", "red raiders", "bruins", "buckeyes",
        "cowboys", "nittany lions", "wolfpack", "golden panthers", "panthers",
        "hawks", "owls", "eagles", "broncos", "braves", "bulls", "buffaloes",
        "bluejays", "rams", "patriots", "colonials", "warriors", "bison",
        "fighting illini", "sycamores", "hawkeyes", "bearcats", "vikings",
        "golden gophers", "cornhuskers", "mean green", "bobcats", "monarchs",
        "scarlet knights", "bearkats", "broncos", "saints", "jaguars",
        "coyotes", "mustangs", "cardinal", "hatters", "orange", "pilots",
        "spiders", "seahawks", "roadrunners", "wolves", "hilltoppers",
        "shockers", "badgers", "retrievers", "ragin' cajuns", "red foxes",
    ]
    for candidate in (norm, norm_st):
        for mascot in _MASCOTS:
            if candidate.endswith(" " + mascot):
                stripped = candidate[: -(len(mascot) + 1)].strip()
                if stripped:
                    for k in torvik_keys:
                        if _normalize_team_for_match(k) == stripped:
                            return k
                    stripped_st = _re.sub(r'\bstate\b', 'st', stripped)
                    if stripped_st != stripped:
                        for k in torvik_keys:
                            if _normalize_team_for_match(k) == stripped_st:
                                return k
    # Fallback: prefix match for mascot-appended names ("wisconsin badgers" -> "wisconsin")
    # Check BOTH directions but require >= 65% length overlap to prevent
    # "florida international" matching "florida"
    best, best_len = None, 0
    for candidate in (norm, norm_st):
        for k in torvik_keys:
            nk = _normalize_team_for_match(k)
            if not nk:
                continue
            matched = False
            if candidate.startswith(nk + " "):
                # candidate is longer (e.g. "wisconsin badgers" startswith "wisconsin")
                # Require the torvik key to be >= 65% of the candidate length
                if len(nk) >= 0.65 * len(candidate) and len(nk) > best_len:
                    matched = True
            elif nk.startswith(candidate + " "):
                # torvik key is longer (e.g. "florida st" startswith "florida")
                # Only match if candidate is >= 65% of torvik key length
                if len(candidate) >= 0.65 * len(nk) and len(candidate) > best_len:
                    matched = True
            if matched:
                best, best_len = k, max(len(nk), len(candidate))
    return best


def compute_conf_strength_scores(merged):
    """Derive conf_strength_score (0-1) from Torvik conf_adj_o/conf_adj_d.

    Teams in stronger conferences have conf_adj_o > adj_o (conference adjustment boosts them).
    Formula: raw = (conf_adj_o - adj_o + adj_d - conf_adj_d) / 20.
    Normalize across all teams so min=0, max=1.

    M1.2: Alternative grading could use raw conf_adj, KenPom conf ratings, or
    conference-level aggregates. Current formula measures per-team conference boost.
    """
    raw_scores = []
    for team, row in merged.items():
        conf_o = row.get("conf_adj_o")
        conf_d = row.get("conf_adj_d")
        adj_o = row.get("adj_o")
        adj_d = row.get("adj_d")
        if conf_o is not None and conf_d is not None and adj_o is not None and adj_d is not None:
            raw = (conf_o - adj_o + adj_d - conf_d) / 20.0
            raw_scores.append((team, raw))
    if not raw_scores:
        return
    vals = [r for _, r in raw_scores]
    lo, hi = min(vals), max(vals)
    span = hi - lo if hi > lo else 1.0
    for team, raw in raw_scores:
        merged[team]["conf_strength_score"] = round(max(0.0, min(1.0, (raw - lo) / span)), 4)


def merge_sources(torvik, kenpom, evanmiya):
    """Merge by normalized team name. Torvik is base; KenPom and Evan Miya overlay."""
    merged = {}
    for team, row in torvik.items():
        merged[team] = dict(row)
    torvik_keys = set(merged.keys())
    for team, row in kenpom.items():
        key = _find_torvik_key(team, torvik_keys) or team
        if key not in merged:
            merged[key] = {}
        merged[key]["luck"] = row.get("luck", 0)
        if row.get("kp_adj_o"):
            merged[key]["kp_adj_o"] = row["kp_adj_o"]
        if row.get("kp_adj_d"):
            merged[key]["kp_adj_d"] = row["kp_adj_d"]
        if row.get("kp_adj_tempo"):
            merged[key]["kp_adj_tempo"] = row["kp_adj_tempo"]
    for team, row in evanmiya.items():
        key = _find_torvik_key(team, torvik_keys) or team
        if key not in merged:
            merged[key] = {}
        for k, v in row.items():
            merged[key][k] = v
    compute_conf_strength_scores(merged)
    return merged


def run_fetch_torvik(year):
    """Run fetch_torvik.py and return True if we have data."""
    import subprocess
    p = subprocess.run(
        [sys.executable, os.path.join(SCRIPT_DIR, "fetch_torvik.py"), str(year)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        print(p.stderr or p.stdout or "fetch_torvik failed")
        return False
    return os.path.isfile(os.path.join(DATA_DIR, f"torvik_{year}.json"))


def run_fetch_conf_tourney(year):
    """Run fetch_conf_tourney.py --scrape and return True if we have data."""
    import subprocess
    p = subprocess.run(
        [sys.executable, os.path.join(SCRIPT_DIR, "fetch_conf_tourney.py"), "--scrape", str(year)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        print(p.stderr or p.stdout or "fetch_conf_tourney failed")
        return False
    path = os.path.join(DATA_DIR, f"conf_tourney_{year}.json")
    if not os.path.isfile(path):
        return False
    data = load_json(path)
    teams = data.get("teams", {}) if isinstance(data, dict) else {}
    return len(teams) > 0


def run_fetch_injuries(year, from_csv=None, enrich=False):
    """Run fetch_injuries.py and return True if we have data."""
    import subprocess
    cmd = [sys.executable, os.path.join(SCRIPT_DIR, "fetch_injuries.py"), str(year)]
    if from_csv:
        cmd = [sys.executable, os.path.join(SCRIPT_DIR, "fetch_injuries.py"),
               "--from-csv", from_csv, str(year)]
    if enrich:
        cmd.append("--enrich")
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stderr or p.stdout or "fetch_injuries failed")
        return False
    path = os.path.join(DATA_DIR, f"injuries_{year}.json")
    if not os.path.isfile(path):
        return False
    data = load_json(path)
    return isinstance(data, dict) and len(data) > 0


def build_merged_teams(year=2026, *, fetch_conf_tourney=False, fetch_injuries_flag=False,
                       skip_torvik_fetch=False):
    print(f"Data merge for {year}")
    print("=" * 50)

    torvik_path = os.path.join(DATA_DIR, f"torvik_{year}.json")
    if not os.path.isfile(torvik_path) and not skip_torvik_fetch:
        print("Torvik data not found. Running fetch_torvik.py...")
        if not run_fetch_torvik(year):
            print("Torvik fetch failed. Create data/torvik_YYYY.json manually or run scripts/fetch_torvik.py")
            sys.exit(1)
    elif not os.path.isfile(torvik_path):
        print("Torvik data missing. Run: python scripts/fetch_torvik.py")
        sys.exit(1)

    torvik = load_torvik(year)
    if not torvik:
        print("No Torvik records loaded. Check data/torvik_YYYY.json")
        sys.exit(1)
    # Sanitize: if >80% of teams have zero efg_pct/blk_rate, adv data is corrupt — strip it
    _BAD_ADV_FIELDS = ("efg_pct", "efg_d", "blk_rate", "ast_rate", "to_rate", "to_rate_d", "opp_orb_rate",
                       "avg_experience", "experience", "two_pt_pct", "two_pt_pct_d",
                       "three_pt_pct", "three_pt_pct_d", "ft_rate", "ft_rate_d", "ft_pct", "orb_rate",
                       "ppp_off", "ppp_def")
    sample = list(torvik.values())[:min(100, len(torvik))]
    zeros = sum(1 for r in sample if r.get("efg_pct") == 0 and r.get("blk_rate") == 0)
    if zeros >= len(sample) * 0.8:
        for row in torvik.values():
            for k in _BAD_ADV_FIELDS:
                row.pop(k, None)
        print(f"  Sanitized: removed corrupt adv stats ({zeros}/{len(sample)} teams had zeros)")
    print(f"Torvik: {len(torvik)} teams")

    kenpom = load_kenpom(year)
    if kenpom:
        print(f"KenPom: {len(kenpom)} teams (luck overlay)")
    else:
        print("KenPom: not used (optional)")

    evanmiya = load_evanmiya(year)
    if not evanmiya and os.path.isfile(os.path.join(DATA_DIR, f"evanmiya_{year}.csv")):
        print("Evan Miya CSV found. Run: python scripts/fetch_evanmiya.py")
    if evanmiya:
        print(f"Evan Miya: {len(evanmiya)} teams (star_score overlay)")

    merged = merge_sources(torvik, kenpom, evanmiya)

    existing_rosters = load_existing_rosters(year)
    if existing_rosters:
        restored = merge_existing_rosters(merged, existing_rosters)
        if restored:
            print(f"Roster fallback: {restored} teams")

    coaches_data = load_coaches(year)
    if coaches_data:
        merge_coaches(merged, coaches_data)
        print(f"Coaches: {len(coaches_data)} teams (coach overlay)")

    # Derive ppg/opp_ppg from ppp_off, ppp_def, adj_tempo when missing
    for team, row in merged.items():
        tempo = row.get("adj_tempo")
        if tempo is None:
            continue
        if row.get("ppg") is None and row.get("ppp_off") is not None:
            row["ppg"] = round(row["ppp_off"] * tempo, 1)
        if row.get("opp_ppg") is None and row.get("ppp_def") is not None:
            row["opp_ppg"] = round(row["ppp_def"] * tempo, 1)

    momentum_data = load_momentum(year)
    if momentum_data:
        merge_momentum(merged, momentum_data)
        print(f"Momentum: {len(momentum_data)} teams (recent form overlay)")

    if fetch_conf_tourney:
        conf_path = os.path.join(DATA_DIR, f"conf_tourney_{year}.json")
        if not os.path.isfile(conf_path) or not load_conf_tourney(year):
            print("Conf tourney data not found or empty. Running fetch_conf_tourney.py --scrape...")
            if run_fetch_conf_tourney(year):
                print("  Scraped conf tourney results")
            else:
                print("  Conf tourney scrape failed (optional; continuing without)")

    conf_tourney_data = load_conf_tourney(year)
    if conf_tourney_data:
        merge_conf_tourney_momentum(merged, conf_tourney_data)
        print(f"Conf tourney: {len(conf_tourney_data)} teams (momentum overlay)")

    # Ensure injuries JSON exists (run fetch_injuries if CSV present and stale)
    injuries_json = os.path.join(DATA_DIR, f"injuries_{year}.json")
    injuries_csv = os.path.join(DATA_DIR, f"injuries_{year}.csv")
    csv_ok = os.path.isfile(injuries_csv)
    json_ok = os.path.isfile(injuries_json)
    csv_newer = csv_ok and json_ok and os.path.getmtime(injuries_csv) > os.path.getmtime(injuries_json)
    if fetch_injuries_flag or (csv_ok and (not json_ok or csv_newer)):
        if run_fetch_injuries(year, from_csv=injuries_csv if csv_ok else None, enrich=True):
            print("  Ran fetch_injuries (from CSV or --fetch-injuries)")

    injuries_data = load_injuries(year)
    if injuries_data:
        merge_injuries(merged, injuries_data)
        print(f"Injuries: {len(injuries_data)} teams with injury data")
    # Output list of dicts with team name in each row
    out_list = []
    for team, row in merged.items():
        r = dict(row)
        r["team"] = team
        out_list.append(r)

    out_path = os.path.join(DATA_DIR, f"teams_merged_{year}.json")
    with open(out_path, "w") as f:
        json.dump(out_list, f, indent=2)
    print(f"\nMerged {len(out_list)} teams -> {out_path}")
    record_data_date(year)
    return 0


def record_data_date(year, today=None):
    """The site shows this as the data date; file times would give the build date."""
    path = os.path.join(DATA_DIR, "data_dates.json")
    dates = {}
    if os.path.isfile(path):
        with open(path) as f:
            dates = json.load(f)
    dates[str(year)] = (today or date.today()).isoformat()
    with open(path, "w") as f:
        json.dump(dict(sorted(dates.items())), f, indent=2)
        f.write("\n")


def main():
    year = 2026
    args = sys.argv[1:]
    fetch_conf_tourney = False
    fetch_injuries_flag = False
    for a in args:
        if a == "--no-fetch":
            continue
        if a == "--fetch-conf-tourney":
            fetch_conf_tourney = True
            continue
        if a == "--fetch-injuries":
            fetch_injuries_flag = True
            continue
        try:
            year = int(a)
            break
        except ValueError:
            pass
    skip_torvik_fetch = "--no-fetch" in args

    return build_merged_teams(
        year,
        fetch_conf_tourney=fetch_conf_tourney,
        fetch_injuries_flag=fetch_injuries_flag,
        skip_torvik_fetch=skip_torvik_fetch,
    )


if __name__ == "__main__":
    sys.exit(main())
