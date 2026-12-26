# Premier League points forecast

A gameweek-by-gameweek forecast of Fantasy Premier League points, published as one
self-contained HTML card: a forecast for every player, a legal model XI on a pitch, expected
goals for each fixture, and a five-gameweek fixture-difficulty view.

![The gameweek 17 card](fpl-card-gw17.png)

## What it forecasts

- **Expected points for every player in the gameweek**, built up from expected minutes,
  P(plays 60+), expected goals, expected assists, clean-sheet probability, goals conceded and
  a bonus term. Nothing is a black box: every player's number is the sum of its five parts,
  and the card shows the parts.
- **A legal squad and starting XI** under FPL rules (£100m budget, 2 goalkeepers / 5 defenders /
  5 midfielders / 3 forwards, at most 3 players from one club, a valid formation), chosen to
  maximise the sum of expected points.
- **Expected goals per fixture** for all ten matches, plus every team's next five gameweeks with
  a 1–5 difficulty rating per position.

## Data

- **FPL public API** (`fantasy.premierleague.com/api/bootstrap-static/` and `/fixtures/`):
  players, prices, positions, team strength, injury and suspension flags, fixtures.
- **Past-season player history** from the same API, keyed by FPL element id: per-season totals
  for minutes, goals, assists, clean sheets, xG, xA, BPS, ICT and defensive contribution. Used to
  build priors for players with no current-season record.
- No paid feeds and no proprietary data. StatsBomb open data was considered and left out: its
  men's league coverage is partial, so it cannot carry a full-season forecast.

## Method

A structural model, not machine learning. Four layers:

1. **Team ratings.** An attack and a defence rating per club, fitted to goals scored and conceded.
   Fixture expected goals are `λ_home = K_HOME · attack(home) · defence(away)` and
   `λ_away = K_AWAY · attack(away) · defence(home)`, with `K_HOME = 1.531` and `K_AWAY = 1.245`
   calibrated so the model reproduces the card's own expected goals exactly rather than
   inventing a second opinion.
2. **Player expected points.** Position base rates (goals, assists, goals conceded per 90) scaled
   by the fixture's λ, plus `exp(-λ_against)` for the clean sheet, plus position-specific
   penalty and bonus terms.
3. **Minutes.** A P(play) map and expected minutes per player, then an availability layer that
   overrides both from the FPL flag: a definite absence goes to zero, a doubt scales the whole
   forecast by `chance_of_playing`.
4. **Selection.** A mixed-integer program (`scipy.optimize.milp`) over expected points, subject
   to the squad and formation constraints.

## What the backtest measured

**Protocol.** Train on 2022/23 and 2023/24, freeze the model at gameweek 4 of 2025/26, then
predict gameweeks 4 to 16 without looking at any result: 13 gameweeks, 686 players.

**A realistic manager** (one squad built at GW4, one free transfer a week, −4 points for extra
transfers, prices moving, no chips):

| | points | per gameweek |
| --- | --- | --- |
| model | 665 | 51.2 |
| model with the availability layer on | 658 | 50.6 |
| never touching the first squad | 652 | 50.2 |

All thirteen weeks of transfers were worth about 6 points, and the model never found a transfer
worth taking a −4 hit for. That is the honest size of the edge at this stage.

**An unlimited-transfer variant** (rebuild the whole squad every gameweek, i.e. a wildcard every
week — not something a real manager can do):

| | points | per gameweek |
| --- | --- | --- |
| model | 714 | 54.9 |
| most expensive legal squad | 535 | 41.2 |
| random legal squad (mean of 1,000 draws) | — | 16.4 |

The model beat the most expensive squad in 9 of 13 gameweeks. The gap is +13.8 points per
gameweek, about two standard errors, 95% CI +0.9 to +26.5; drop the two biggest gameweeks and it
falls to 6.9. Ahead of the noise, not statistically proven.

**Probability calibration** (8,746 predictions, gameweeks 4 to 15): Brier score 0.0315, log loss
0.122. The top tenth of players by predicted probability was predicted 17% and actually scored
18%, which is a close match on average.

**Layer by layer, against the baseline it has to beat:**

- *Minutes.* Assume last gameweek's minutes: MAE 11.29. Last-three average: 12.49. Season
  average: 14.09. The first minutes model reached MAE 11.24, five hundredths of a minute better,
  which is inside the noise, but cut RMSE from 24.70 to 22.52.
- *Availability.* Player-level error 1.131 → 1.050 (7% better). Players flagged injured were
  forecast 0.30 points and scored 0.01. At squad level the gain was +0.77 points per gameweek,
  t = 0.86, which is within noise.
- *Opponent strength.* Real but small on attackers, so it enters the forecast modestly.

## How to run

Python 3.11 or newer, with NumPy, SciPy and Pillow.

```sh
pip install -r requirements.txt
python rebuild_card.py              # live pull from the FPL API
python rebuild_card.py --offline    # use the cached bootstrap instead
python rebuild_card.py --out card.html
```

The script refreshes an existing card rather than generating one from scratch: it loads a
template card, pulls live data, recomputes expected points, and patches the template. Set
`TEMPLATE` at the top of the script to the card you want to refresh. That template is a card you
generated yourself on an earlier run; it is not shipped here, for the reason below.

## What is not in this repository

The built card and the cached history file are not included. The card reproduces Premier League
player photographs and data, and the Premier League's terms do not permit redistributing that
material or building a database from it, so a public copy of either file would be redistribution.
The script pulls what it needs live from the FPL API when it runs, and the figure above is a
screenshot of one gameweek's output.

## Known limits

- **The model is a formula, not learned.** The backtest says the headroom is in better inputs,
  not better tuning: minutes and a longer history, in that order.
- **Minutes are the biggest source of error**, not goals. The model does not know who gets
  rotated.
- **Name matching between the card and historical data is a real problem.** Exact name matching
  worked for 3 of 665 players, because the card says "Saka" and the history says "Bukayo Saka".
  Team plus name reached 473 of 665 (69%), with 24 ambiguous and 189 unmatched. Anything
  unmatched is recorded as "no history", never guessed.
- **Bonus points are not modelled per player** — a position average is used, which under-rates
  players who collect bonus regularly.
- **`chance_of_playing` is current-only**, so it cannot be used in a backtest of past gameweeks.
