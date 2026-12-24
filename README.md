# Bracket Brain — March Madness Prediction Engine

Fills out a complete 63-game NCAA tournament bracket, with a win probability, projected spread and factor-by-factor breakdown for every game, plus championship odds from 10,000 Monte Carlo simulations.

**Live demo: [bracket-brain.onrender.com](https://bracket-brain.onrender.com)** (free hosting: the first visit after a quiet spell takes about 15 seconds)

![The 2026 bracket with the model's picks graded against real results](docs/screenshot.jpg)

## Results

Scored on every NCAA tournament game from 2008 to 2026 (1,134 games; no 2020 tournament). Lower Brier is better.

| Model | Brier | Accuracy |
|---|---|---|
| Seed only (always take the better seed) | 0.1908 | 70.9% |
| Efficiency only (one feature: adjusted efficiency margin) | 0.1662 | 74.7% |
| **Full model (deployed)** | **0.1606** | **76.2%** |

The full model **only modestly beats the efficiency-only baseline**: 1.5 points of accuracy and a 3.4% lower Brier score. Most of the edge over picking seeds comes from efficiency ratings alone. On 2008–2025, the actual champion was in the model's top 3 by title odds in 15 of 17 tournaments.

The figure is 1,134 games and 0.1606, not the 1,071 games and 0.166 of the earlier 2008–2025 fit, because 2026 has since been added to the final training set. It is an in-sample score: the deployed parameters were fit on the games it is measured on.

**Read these numbers as backtest fit, not forecasting skill**, for two reasons:

- **The team ratings are end-of-season ratings**, so they include the results of the tournament games being predicted. Both the full model and the efficiency baseline benefit, and a real pre-tournament forecast should be expected to score worse.
- **No year is fully held out.** The parameter search scores one shared parameter set against each year from 2017 on (it does not refit per fold), and that included 2026.

Reproduce every figure above (read-only; add `--resim` to re-run the simulations, about 20 minutes):

```bash
python3 scripts/verify_claims.py
```

## What it does

- Interactive bracket: click a team to lock your pick, then re-simulate the rest
- Win probability, projected spread and score, and a Lock / Strong / Lean / Toss-up tier for every game
- Matchup breakdown showing how much each factor moved the margin, with injury what-ifs
- Past years graded against what really happened: a pick counts only if that team won a game in that round
- Simulate plays a new random tournament from the win probabilities; the "Chaos" slider adds upsets on top (a heuristic; it does not change the probabilities). Reset returns to the model's own picks
- Optional Claude-written matchup notes when generating brackets offline (the live site makes no paid API calls)

## How it works

For each matchup the model computes expected efficiency (offense against opposing defense, tempo-adjusted), adjusts for schedule strength, coaching, program history, roster and possession factors, and converts the projected margin to a win probability with a Gaussian CDF. Weights are fit with `scipy.optimize.differential_evolution` to minimize Brier score (`scripts/calibrate.py`).

Data comes from Bart Torvik, EvanMiya, ESPN, Sports-Reference, [danvk/march-madness-data](https://github.com/danvk/march-madness-data), BracketMatrix and Wikipedia.

## Known limitations

- Tempo: for 2008-2022 the model uses a placeholder of 67.5 possessions for every team, although each team's raw tempo is in the data. The page shows the raw figure; the model does not read it. Rerunning those 14 years with raw tempo changes 10 of 882 picks and one champion (2015: Kentucky to Villanova).
- No real points-per-game data, so it is not shown. The `ppg` and `opp_ppg` columns hold free-throw percentages in some seasons and estimates in others. The model does not use them.
- Each year is only 63 games, so single-year scores are noisy.
- Accuracy falls in the middle rounds (about 78% in the Round of 64, 68% in the Elite 8). Final Four and title games are too few (36 and 18) to read anything into.
- It is a favorite-picking model with a selective upset call, not an upset hunter.
- The `efficiency only` baseline uses a fixed, untuned scale.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --reload        # http://localhost:8000
pytest tests/
# tests/test_browser.py drives the page in Google Chrome; it is skipped unless you
# pip install -r requirements-browser.txt
```

## Deployment

The same code runs two ways:

- **Render / Docker** (current demo): the FastAPI app serves the page and the API (`Dockerfile`, `render.yaml`).
- **Vercel**: `python3 scripts/build_static.py` writes `site/`, which holds the page, default brackets, actual results, odds and benchmark as files. The FastAPI app runs as one Python function (`api/index.py`) on the same domain for re-simulation, matchup analysis and injury what-ifs. `vercel.json` sets up both; no environment variables are needed.

On Vercel, injury writes are always refused, rate limits are counted per instance, and simulations are capped at 10,000. The function installs only `api/requirements.txt`, so live ESPN scores for a tournament still in progress are unavailable there (that needs `requests`).

| Variable (API server) | Purpose |
|---|---|
| `INJURY_ADMIN_TOKEN` | Enables `POST /injuries/{year}/update` for requests sending `Authorization: Bearer <token>`. Unset, all writes are refused. Writes also need `data/torvik_YYYY.json`, which is not in the repo, so hosted deploys refuse them. |
| `ALLOWED_ORIGINS` | Extra comma-separated origins allowed to call the API. `https://bracketbrain.matthewgennarelli.com` and localhost are always allowed. |

Set `BB_API_BASE` when building the static site to point it at an API on another host.

## Data Pipeline

### Step 1: Torvik Ratings

```bash
curl -sL -o "data/torvik_YYYY_raw.csv" \
  "https://barttorvik.com/YYYY_team_results.csv" \
  -H "User-Agent: Mozilla/5.0"
python scripts/fetch_torvik.py --from-csv data/torvik_YYYY_raw.csv YYYY
```

### Step 2: Merge Team Data

```bash
python scripts/fetch_data.py YYYY
```

### Step 3: Bracket

```bash
# Projected bracket from BracketMatrix
python scripts/fetch_brackets.py projected 2026
cp data/bracket_2026_projected.json data/bracket_2026.json

# Or historical (danvk 2010-2024, Sports-Reference 2025+)
python scripts/fetch_brackets.py historical YYYY
python scripts/merge_bracket_stats.py YYYY
```

### Step 4: Run

```bash
python run.py                          # generates output/index.html
python run.py --sims 50000            # more Monte Carlo sims
python run.py --upset 0.3             # 30% upset aggressiveness
python run.py --bracket data/bracket_2025.json
```

### Step 5 (Optional): Claude Analysis

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python run.py                          # automatically uses Claude when key is set
# Or generate analysis separately:
python scripts/generate_analysis.py --data output/index_data.json --year 2026
```

Analysis is cached in `data/analysis_cache_YYYY.json` to avoid redundant API calls.

## Training and Calibration

### Extract historical results

```bash
python scripts/extract_results.py    # downloads 2008-2026 results (danvk + Sports-Reference)
```

Produces `data/results_all.json` with 1,134 games (18 tournament years, 2020 excluded) including teams, seeds, scores, winners, margins, and upset flags. The deployed calibration trains on all 1,134 games, including the most recent complete year.

### Calibrate model parameters

```bash
python scripts/calibrate.py
```

Fits `ModelConfig` parameters to minimize Brier score and saves `data/calibrated_config.json`. Its default mode scores one shared parameter set year by year, so its scores are in-sample; see [Results](#results). `data/calibrated_config_holdout2026.json` is the earlier fit whose final step used 2008–2025 only.

### Backtest

```bash
python backtest.py 2017 2019 2021 2023 2024 2025
```

## Output Structure

`output/index.html` — Interactive bracket picker with traditional bracket layout, click-to-pick, upset slider, analysis panels, and Monte Carlo odds.

`output/index_data.json` — Raw data for all picks and Monte Carlo results.

## Project Structure

```
engine.py                    # Prediction model, bracket generation, calibrated config
run.py                       # Main entry — generates interactive bracket HTML
backtest.py                  # Score picks against actual historical results
scripts/
  build_static.py            # Static version of the site
  verify_claims.py           # Recompute the README's headline numbers
  extract_results.py         # Extract game results (danvk 2010-2024, SR 2025+)
  calibrate.py               # Optimize model parameters via Brier score
  generate_analysis.py       # Claude-powered matchup analysis with caching
  fetch_torvik.py            # Torvik T-Rank CSV parser
  fetch_conf_tourney.py      # Conference tournament results (champions/finalists)
  fetch_data.py               # Merge team data sources
  fetch_brackets.py          # Historical + projected brackets
  merge_bracket_stats.py     # Enrich bracket with team stats
  reliability_diagram.py     # Per-probability-bin calibration check
  sources/
    sports_reference.py      # SR bracket scraper (brackets + results)
    danvk_brackets.py        # danvk GitHub data fetcher
    bracket_matrix.py        # BracketMatrix projected bracket scraper
data/
  calibrated_config.json     # Trained model parameters
  results_all.json           # 1,134 historical game results (2008-2026)
  analysis_cache_YYYY.json   # Cached Claude analyses
  torvik_YYYY.json           # Parsed team stats
  conf_tourney_YYYY.json     # Conference tournament results (optional)
  teams_merged_YYYY.json     # Merged team data
  bracket_YYYY.json          # Tournament brackets
output/
  index.html                 # Interactive bracket page
  index_data.json            # Raw output data
```

## Troubleshooting

### Torvik download fails
Use `curl` with a browser User-Agent header, or download in your browser. See Step 1.

### Bracket has placeholder stats
Run `python scripts/merge_bracket_stats.py YYYY` after building teams_merged.

### Want to re-calibrate
Run `python scripts/extract_results.py` then `python scripts/calibrate.py`.

### Claude analysis not working
Ensure `ANTHROPIC_API_KEY` is set. The script falls back to template analysis gracefully.

## Built By
Matt Gennarelli
