"""
Browser tests: drive the real page in Chrome against a local server.

Skipped when playwright is not installed (pip install -r requirements-browser.txt).
"""
import json
import os
import re
import socket
import sys
import threading
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import uvicorn

import api

YEARS = api._available_years()
ALL_GAMES = 63


@pytest.fixture(scope="module")
def base_url():
    original = dict(api._RATE_LIMITS)
    api._RATE_LIMITS.update({k: 10**9 for k in original})
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(10)
    api._RATE_LIMITS.update(original)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        yield b
        b.close()


def _open(browser, base_url, width=1440, height=900, path=""):
    page = browser.new_page(viewport={"width": width, "height": height})
    page.errors = []
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.goto(base_url + "/" + path)
    _settle(page)
    return page


@pytest.fixture
def page(browser, base_url):
    pg = _open(browser, base_url)
    yield pg
    assert pg.errors == []
    pg.close()


def _settle(page):
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(250)


def _year(page, year):
    page.select_option("#year-select", str(year))
    _settle(page)


def _tab(page, name):
    page.locator(".tab-btn", has_text=name).click()
    _settle(page)


def _field(year):
    with open(os.path.join(ROOT, "data", f"bracket_{year}.json")) as f:
        return {t["team"] for r in json.load(f)["regions"].values() for t in r}


def _picks(page):
    """Winner shown in each of the 63 games of the Bracket tab."""
    return page.evaluate(
        """() => Object.fromEntries([...document.querySelectorAll('#bracket-wrap .game')]
             .map(g => [g.dataset.gameId, g.querySelector('.team-slot.picked .tm')?.textContent || '']))"""
    )


def _champion(page):
    return page.inner_text("#champ-name").strip()


def _r64_teams(page, wrap):
    names = page.locator(f"{wrap} .round:first-of-type .team-slot .tm").all_inner_texts()
    return {n.strip() for n in names}


def _simulate(page):
    with page.expect_response(lambda r: r.url.endswith("/simulate")):
        page.click("#sim-btn")
    page.wait_for_function("() => !document.getElementById('sim-btn').disabled")
    _settle(page)


def _open_analysis(page, game_id):
    page.evaluate("id => showAnalysis(id)", game_id)
    page.wait_for_selector("#analysis-content h3")
    return page.inner_text("#analysis-content")


# 1. Every tab follows the year -------------------------------------------------

def test_year_change_on_actual_results_updates_it(page):
    _tab(page, "Actual Results")
    _year(page, 2019)
    assert page.inner_text("#actual-year-label") == "2019"
    assert _r64_teams(page, "#actual-bracket-wrap") == _field(2019)


def test_fast_year_switching_leaves_every_tab_on_the_last_year(page):
    for tab in ("Actual Results", "Championship", "Bracket"):
        _tab(page, tab)
        page.evaluate("""() => { for (const y of ['2015', '2021', '2009', '2012']) {
            const s = document.getElementById('year-select'); s.value = y; onYearChange(y); } }""")
        _settle(page)
        field = _field(2012)
        assert _r64_teams(page, "#bracket-wrap") == field
        _tab(page, "Championship")
        odds = page.locator("#odds-table tr td:nth-child(2)").all_inner_texts()
        assert odds and all(any(t in row for t in field) for row in odds)
        _tab(page, "Actual Results")
        assert _r64_teams(page, "#actual-bracket-wrap") == field


# 2. Simulate -------------------------------------------------------------------

def test_simulate_at_zero_chaos_plays_a_new_tournament_each_click(page):
    model = _picks(page)
    runs = []
    for _ in range(3):
        _simulate(page)
        runs.append(_picks(page))
    assert all(len([v for v in r.values() if v]) == ALL_GAMES for r in runs)
    assert model != runs[0] and runs[0] != runs[1] and runs[1] != runs[2]
    assert _champion(page) == runs[-1]["FF-2-0"]


def test_simulate_highlights_exactly_the_changed_games(page):
    before = _picks(page)
    _simulate(page)
    after = _picks(page)
    changed = set(page.evaluate(
        "() => [...document.querySelectorAll('#bracket-wrap .game.changed')].map(g => g.dataset.gameId)"))
    assert changed == {g for g in after if after[g] != before[g]}
    assert _champion(page) in page.inner_text("#sim-result")


def test_random_brackets_are_never_cached(browser, base_url):
    from fastapi.testclient import TestClient
    client = TestClient(api.app)

    def draws(fn):
        return {json.dumps([p["pick"] for p in fn().json()["picks"]["picks"]]) for _ in range(4)}

    assert len(draws(lambda: client.get("/bracket/2026?upset_aggression=0.6&live=true"))) > 1
    assert len(draws(lambda: client.post("/bracket/2026/simulate", json={"sample": True}))) > 1


def test_moving_the_slider_does_not_simulate_and_reset_restores_the_model(page):
    model = _picks(page)
    page.fill("#upset-slider", "80")
    page.wait_for_timeout(900)
    _settle(page)
    assert _picks(page) == model
    _simulate(page)
    assert _picks(page) != model
    page.click("button[aria-label='Reset all picks']")
    _settle(page)
    assert _picks(page) == model


def test_a_locked_later_round_pick_survives_simulate(page):
    team = _picks(page)["FF-2-0"]
    underdog = page.evaluate("() => bracketState['South-16-0'].teamB")
    page.evaluate("t => togglePick('South-16-0', t)", underdog)
    for _ in range(3):
        _simulate(page)
        assert _picks(page)["South-16-0"] == underdog
    assert team


# 3. Scores ---------------------------------------------------------------------

@pytest.mark.parametrize("year", YEARS)
def test_all_63_scores_show(page, year):
    _year(page, year)
    _tab(page, "Actual Results")
    scores = page.locator("#actual-bracket-wrap .team-slot .sc").all_inner_texts()
    assert len(scores) == 2 * ALL_GAMES
    assert sum(bool(s.strip()) for s in scores) == 2 * ALL_GAMES


# 4. Accuracy -------------------------------------------------------------------

def _winners_by_round(year):
    with open(os.path.join(ROOT, "data", f"bracket_actual_{year}.json")) as f:
        picks = json.load(f)["picks"]["picks"]
    out = {}
    for p in picks:
        out.setdefault(p["round"], set()).add(p["pick"])
    return out


@pytest.mark.parametrize("year", [2024, 2026, 2011])
def test_accuracy_grades_all_63_picks(page, year):
    _year(page, year)
    winners = _winners_by_round(year)
    right = sum(
        team in winners[2 if g == "FF-2-0" else 4 if g.startswith("FF") else int(g.split("-")[1])]
        for g, team in _picks(page).items()
    )
    assert f"{right}/{ALL_GAMES}" in page.inner_text("#provenance-summary")
    assert page.locator("#bracket-wrap .game .mark-right").count() == right
    assert page.locator("#bracket-wrap .game .mark-wrong").count() == ALL_GAMES - right


def test_2024_uconn_title_counts_as_correct(page):
    _year(page, 2024)
    assert page.locator('#bracket-wrap .game[data-game-id="FF-2-0"] .team-slot.picked .mark-right').count() == 1


# 5. Placeholders ---------------------------------------------------------------

def test_placeholder_stats_say_not_available(page):
    _year(page, 2019)
    text = _open_analysis(page, "South-64-0")
    assert "67.5" not in text


def test_missing_sections_say_so(page):
    _year(page, 2008)
    text = _open_analysis(page, "South-64-0")
    assert re.search(r"EvanMiya Ratings\s+Not available for this year", text, re.I)


@pytest.mark.parametrize("year", [2012, 2019, 2024])
def test_every_matchup_analysis_loads_and_matches_the_bracket(page, year):
    _year(page, year)
    bad = page.evaluate("""async () => {
        const out = [];
        for (const p of PICKS) {
            const region = p.region ? `&region=${encodeURIComponent(p.region)}` : '';
            const url = `/analyze?team_a=${encodeURIComponent(p.team_a)}&team_b=${encodeURIComponent(p.team_b)}`
              + `&year=${currentYear}&seed_a=${p.seed_a}&seed_b=${p.seed_b}${region}&round_name=${encodeURIComponent(p.round_name)}`;
            const r = await fetch(url);
            const a = r.ok ? await r.json() : null;
            if (!a || Math.abs(a.win_prob_a - p.win_prob_a) > 0.0005) out.push(p.game_id);
        }
        return out;
    }""")
    assert bad == []


# 6. Data date ------------------------------------------------------------------

def test_header_shows_the_data_date_of_the_selected_year(page):
    with open(os.path.join(ROOT, "data", "data_dates.json")) as f:
        dates = json.load(f)
    from datetime import date
    for year in (2026, 2012):
        _year(page, year)
        d = date.fromisoformat(dates[str(year)])
        assert page.inner_text("#meta-updated") == f"Data: {d:%b} {d.day}, {d.year}"


# 7. One color system -----------------------------------------------------------

def _rgb(page, var):
    return page.evaluate(
        """v => { const d = document.createElement('div'); d.style.color = `var(${v})`;
                  document.body.appendChild(d); const c = getComputedStyle(d).color; d.remove(); return c; }""", var)


def test_picks_are_blue_and_every_tab_has_the_legend(page):
    blue = _rgb(page, "--primary")
    slot = page.locator("#bracket-wrap .team-slot.picked").first
    assert slot.evaluate("e => getComputedStyle(e).borderTopColor") == blue
    assert slot.locator(".tm").evaluate("e => getComputedStyle(e).color") == blue
    for tab in ("Bracket", "Championship", "Actual Results"):
        _tab(page, tab)
        legend = page.inner_text("#legend")
        for word in ("Pick", "Correct", "Wrong", "Not played"):
            assert word in legend
    _tab(page, "Bracket")
    _open_analysis(page, "South-64-0")
    assert page.locator(".ap-bar-a").evaluate("e => getComputedStyle(e).backgroundColor") != _rgb(page, "--green")


# 8. Champion in the header -----------------------------------------------------

def test_actual_results_hides_the_model_champion(page):
    _tab(page, "Actual Results")
    assert not page.is_visible("#champ-name")
    _tab(page, "Championship")
    assert "can differ" in page.inner_text("#odds-note")


# 9. Layout ---------------------------------------------------------------------

@pytest.mark.parametrize("width", [1200, 1280, 1366, 1440])
def test_laptop_widths_show_the_two_sided_bracket(browser, base_url, width):
    page = _open(browser, base_url, width=width)
    left = page.locator("#bracket-wrap .bracket-cell--tl").bounding_box()
    right = page.locator("#bracket-wrap .bracket-cell--tr").bounding_box()
    assert abs(left["y"] - right["y"]) < 2 and right["x"] > left["x"] + left["width"]
    assert right["x"] + right["width"] <= width
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    page.close()


@pytest.mark.parametrize("width", [390, 800, 1100])
def test_narrower_widths_show_the_phone_view_without_overflow(browser, base_url, width):
    page = _open(browser, base_url, width=width, height=844)
    assert page.is_visible("#mobile-bracket") and not page.is_visible("#bracket-wrap")
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    page.close()


# 10. Small things --------------------------------------------------------------

def test_championship_analysis_is_labelled_championship(page):
    assert "CHAMPIONSHIP" in _open_analysis(page, "FF-2-0").upper().split("\n")[0]


def test_no_lock_together_with_upset_alert(page):
    text = _open_analysis(page, "South-64-0")
    assert not ("Lock" in text and "Upset Alert" in text)


def test_percentages_never_claim_certainty(page):
    for tab in ("Championship", "Bracket"):
        _tab(page, tab)
        body = page.inner_text("body")
        assert not re.search(r"(?<![\d.])(100|0)(\.0)?% ", body.replace("\n", " ").replace("Chaos: 0% ", ""))
    assert "end-of-season" in page.inner_text("#provenance-summary")


def test_formatter_bounds(page):
    assert page.evaluate("[fmtPct(1), fmtPct(0.999), fmtPct(0.004), fmtPct(0), fmtPct(0.5)]") == [
        ">99%", ">99%", "<1%", "<1%", "50%"]


# Sharing and the phone view ----------------------------------------------------

def _share_url(page, base_url):
    return base_url + "/#bracket=" + page.evaluate("encodeBracket()")


def test_share_link_restores_another_year_and_a_simulation(browser, base_url, page):
    _year(page, 2014)
    _simulate(page)
    shown = _picks(page)
    other = _open(browser, _share_url(page, base_url))
    assert other.input_value("#year-select") == "2014"
    assert _picks(other) == shown
    other.close()


def test_phone_round_tabs_and_picks(browser, base_url):
    page = _open(browser, base_url, width=390, height=844)
    _tab(page, "Actual Results")
    page.locator("#actual-mobile-round-tabs button", has_text="S16").click()
    _tab(page, "Bracket")
    page.locator("#mobile-round-tabs button", has_text="R32").click()
    assert page.locator("#mobile-round-tabs .active").inner_text() == "R32"
    _tab(page, "Actual Results")
    assert page.locator("#actual-mobile-round-tabs .active").inner_text() == "S16"
    assert page.errors == []
    page.close()


def test_same_seed_matchups_quote_no_seed_record(page):
    text = _open_analysis(page, "FF-2-0")  # 2026: Duke vs Michigan, both 1 seeds
    assert "1-seeds are" not in text and "100%" not in text
    assert "HISTORICAL CONTEXT" not in text.upper()


def test_an_even_spread_is_not_minus_zero(page):
    _year(page, 2018)
    assert "-0.0" not in _open_analysis(page, "West-64-6")


def test_page_has_a_favicon(page):
    assert page.locator("link[rel=icon]").count() == 1


@pytest.mark.parametrize("year,tempo", [(2008, "68.5"), (2026, "67.1")])
def test_tempo_shown_is_the_real_raw_tempo(page, year, tempo):
    _year(page, year)
    team = {2008: "Kansas", 2026: "Duke"}[year]
    gid = page.evaluate("t => Object.keys(bracketState).find(g => bracketState[g].teamA === t)", team)
    text = _open_analysis(page, gid)
    assert re.search(r"Tempo\s+" + tempo.replace(".", r"\."), text)


@pytest.mark.parametrize("year", [2008, 2015, 2026])
def test_no_points_per_game_without_real_data(page, year):
    _year(page, year)
    assert "PPG" not in _open_analysis(page, "East-64-0")
