#!/usr/bin/env python3
"""Rebuild the gameweek 17 card with team news, availability and a deadline countdown.

    python3 rebuild_card.py                 # live pull from the FPL API
    python3 rebuild_card.py --offline       # use the cached bootstrap instead
    python3 rebuild_card.py --out /path/card.html

It reads the shipped card as the template, refreshes every player's status, chance of playing
and news note from the FPL API, recomputes expected points with the availability layer, adds a
team-news block to every fixture card on the Matches tab, adds a fixture-difficulty column to
the picks table and a five-gameweek fixture wave to the Team tab, stamps the pull time and
the gameweek deadline so the reader can see how old the information is, and adds the ask
tab (fixed-rule answers read straight from the payload) with the player comparison.
"""
import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image
from scipy.optimize import milp, LinearConstraint, Bounds

TEMPLATE = '/downloads/fpl_forecast_gw17-919cbe37.html'
OUT = '/downloads/fpl_forecast_gw17_news.html'
API = 'https://fantasy.premierleague.com/api/bootstrap-static/'
FIXTURES_API = 'https://fantasy.premierleague.com/api/fixtures/'
WAVE_GWS = 5                                   # the fixture wave covers this many gameweeks
PHOTO_API = 'https://resources.premierleague.com/premierleague/photos/players/110x140/p%d.png'
PHOTO_DIR = '/downloads/fpl_photos'
UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36'

# Club colours for the dream-team cards: the shirt the player actually wears, dark text where the
# colour is light enough that white would vanish.
CLUB = {
    'Arsenal': ('#EF0107', '#fff'), 'Aston Villa': ('#670E36', '#fff'), 'Bournemouth': ('#DA291C', '#fff'),
    'Brentford': ('#E30613', '#fff'), 'Brighton': ('#0057B8', '#fff'), 'Chelsea': ('#034694', '#fff'),
    'Coventry City': ('#78D0F3', '#10233f'), 'Crystal Palace': ('#1B458F', '#fff'), 'Everton': ('#003399', '#fff'),
    'Fulham': ('#1a1a1a', '#fff'), 'Hull City': ('#F5A12D', '#3a2200'), 'Ipswich Town': ('#0044AA', '#fff'),
    'Leeds': ('#FFCD00', '#1b1b1b'), 'Liverpool': ('#C8102E', '#fff'), 'Man City': ('#6CABDD', '#10233f'),
    'Man Utd': ('#DA291C', '#fff'), 'Newcastle': ('#241F20', '#fff'), "Nott'm Forest": ('#DD0000', '#fff'),
    'Spurs': ('#132257', '#fff'), 'Sunderland': ('#EB172B', '#fff'),
}
SQUAD_RULE = {'GKP': 2, 'DEF': 5, 'MID': 5, 'FWD': 3}
XI_MIN = {'GKP': 1, 'DEF': 3, 'MID': 2, 'FWD': 1}
XI_MAX = {'GKP': 1, 'DEF': 5, 'MID': 5, 'FWD': 3}
CAIRO = timezone(timedelta(hours=2))          # Egypt has no DST; +02:00 all year
A_PLAY, B_PLAY = 0.050675, -1.392785          # the shipped P(play) map
CACHE_CANDIDATES = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bootstrap_cache.json'),
                    '/workspace/fpl17/bootstrap.json']


def availability_chance(status, chance):
    """Probability the player is available to play, from the FPL flag."""
    if status in ('i', 's', 'u', 'n'):
        return 0.0
    if status == 'd':
        if chance is None or (isinstance(chance, float) and np.isnan(chance)):
            return 0.5
        return float(chance) / 100.0
    if chance == 0:
        return 0.0
    return 1.0


def adjust(exp_minutes, p_play, p60, rest_points, status, chance):
    """Apply the flag: zero for a definite absence, otherwise replace P(play) and scale the rest."""
    c = availability_chance(status, chance)
    p_play = float(p_play)
    if c == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    new_play = min(c, p_play) if p_play > 0 else c
    ratio = new_play / p_play if p_play > 1e-9 else c
    return exp_minutes * ratio, new_play, p60 * ratio, new_play + p60 * ratio + rest_points * ratio

STATUS_LABEL = {'i': 'Injured', 's': 'Suspended', 'n': 'Not in squad', 'd': 'Doubtful', 'u': 'Unavailable'}
STATUS_RANK = {'i': 0, 's': 1, 'n': 2, 'd': 3}


# ---------------------------------------------------------------- fixture difficulty
# The card's model already rates every team for attack and defence, and its expected goals for a
# fixture are a fixed multiple of the two ratings.  K_HOME and K_AWAY are calibrated on the ten
# gameweek 17 fixtures of the shipped payload, so the wave reproduces the card's own expected
# goals exactly rather than inventing a second opinion.  Difficulty is the expected points the
# model gives an average starter of a position in that fixture against the same player in an
# average fixture, cut into the familiar 1-5 scale at fixed points taken from the spread of the
# whole season's fixtures (easiest tenth = 1, hardest tenth = 5).
POS_RATES = {
    'GKP': dict(goals=0.0000, assists=0.0031, conceded=0.0031),
    'DEF': dict(goals=0.0404, assists=0.0711, conceded=0.1115),
    'MID': dict(goals=0.1616, assists=0.1689, conceded=0.3305),
    'FWD': dict(goals=0.4206, assists=0.1639, conceded=0.5845),
}
GOAL_PTS = {'GKP': 10, 'DEF': 6, 'MID': 5, 'FWD': 4}
CS_PTS = {'GKP': 4, 'DEF': 4, 'MID': 1, 'FWD': 0}
POSITIONS = ['GKP', 'DEF', 'MID', 'FWD']
K_HOME, K_AWAY = 1.531, 1.245
MU = (K_HOME + K_AWAY) / 2.0
CUTS = [10, 30, 70, 90]


def fetch_fixtures(offline=False):
    """Every fixture of the season, from the FPL API, with the cached copy as a fallback."""
    if not offline:
        try:
            req = urllib.request.Request(FIXTURES_API, headers={'User-Agent': 'Mozilla/5.0 (fpl-project personal use)'})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode())
        except Exception as exc:                                    # noqa: BLE001
            print('fixtures pull failed (%s), using the cached fixtures' % type(exc).__name__)
    for p in ('/workspace/fpl17/fixtures.json',
              os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures_cache.json')):
        if os.path.exists(p):
            return json.load(open(p))
    return []


def xp_reference(position, lam_for, lam_against):
    r = POS_RATES[position]
    pts = 2.0
    pts += GOAL_PTS[position] * r['goals'] * lam_for / MU
    pts += 3.0 * r['assists'] * lam_for / MU
    pts += CS_PTS[position] * np.exp(-lam_against)
    if position in ('GKP', 'DEF'):
        pts -= 0.5 * r['conceded'] * lam_against / MU
    return pts


def difficulty_scale(att, dfn, fixtures, names):
    vals = {p: [] for p in POSITIONS}
    for f in fixtures:
        h, a = names.get(f['team_h']), names.get(f['team_a'])
        if h not in att or a not in att:
            continue
        lh = K_HOME * att[h] * dfn[a]
        la = K_AWAY * att[a] * dfn[h]
        for lf, lag in ((lh, la), (la, lh)):
            for p in POSITIONS:
                vals[p].append(xp_reference(p, lf, lag) / xp_reference(p, MU, MU))
    return {p: [float(x) for x in np.percentile(vals[p], CUTS)] for p in POSITIONS}


def difficulty(r, cuts):
    c10, c30, c70, c90 = cuts
    if r >= c90:
        return 1
    if r >= c70:
        return 2
    if r >= c30:
        return 3
    if r >= c10:
        return 4
    return 5


def fixture_wave(payload, bs, fixtures, gw):
    """Per team, the next WAVE_GWS fixtures with their difficulty for every position."""
    att = {t['t']: t['att'] for t in payload['teams']}
    dfn = {t['t']: t['def'] for t in payload['teams']}
    names = {t['id']: t['name'] for t in bs['teams']}
    scale = difficulty_scale(att, dfn, fixtures, names)
    gws = list(range(gw, gw + WAVE_GWS))
    wave = {}
    for f in fixtures:
        if f.get('event') not in gws:
            continue
        h, a = names.get(f['team_h']), names.get(f['team_a'])
        if h not in att or a not in att:
            continue
        lh = K_HOME * att[h] * dfn[a]
        la = K_AWAY * att[a] * dfn[h]
        for team, opp, home, lf, lag in ((h, a, True, lh, la), (a, h, False, la, lh)):
            d = {p: difficulty(xp_reference(p, lf, lag) / xp_reference(p, MU, MU), scale[p]) for p in POSITIONS}
            wave.setdefault(team, []).append(dict(
                gw=f['event'], opp=opp, ha='home' if home else 'away',
                gf=round(float(lf), 2), ga=round(float(lag), 2), d=d,
                dd=int(np.clip(round(sum(d.values()) / 4.0), 1, 5))))
    for team in wave:
        wave[team].sort(key=lambda x: x['gw'])
    return wave, gws, scale


# ------------------------------------------------------------------ data
def fetch_bootstrap(offline=False):
    if not offline:
        try:
            req = urllib.request.Request(API, headers={'User-Agent': 'Mozilla/5.0 (fpl-project personal use)'})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode()), 'live'
        except Exception as exc:                                    # noqa: BLE001
            print('live pull failed (%s), trying the cached snapshot' % type(exc).__name__)
    for p in CACHE_CANDIDATES:
        if os.path.exists(p):
            return json.load(open(p)), 'cache'
    sys.exit('no live pull and no cached bootstrap; run once with a working connection')


def team_news(bs, pulled_at):
    """Per team: the players the FPL API currently flags, worst first, dearest first within a status."""
    teams = {t['id']: t['name'] for t in bs['teams']}
    news = {}
    unavail = {}
    for e in bs['elements']:
        st = e['status']
        ch = e['chance_of_playing_next_round']
        t = teams[e['team']]
        if st == 'u':
            unavail[t] = unavail.get(t, 0) + 1
            continue
        if st == 'a' and ch in (None, 100):
            continue
        news.setdefault(t, []).append(dict(
            n=e['web_name'], p={1: 'GKP', 2: 'DEF', 3: 'MID', 4: 'FWD'}[e['element_type']],
            st=st, ch=ch, price=e['now_cost'] / 10.0, note=(e['news'] or '').strip(),
            lab=STATUS_LABEL.get(st, st)))

    for t in news:
        news[t].sort(key=lambda r: (STATUS_RANK.get(r['st'], 9),
                                    r['ch'] if isinstance(r['ch'], (int, float)) else 999,
                                    -r['price'], r['n']))
    for t in news:
        for r in news[t]:
            if isinstance(r['ch'], (int, float)) and r['ch'] > 0:
                r['lab'] = '%s %d%%' % (r['lab'], int(r['ch']))
    return news, unavail


def stamp(bs, gw):
    ev = [e for e in bs['events'] if e['id'] == gw][0]
    dl = datetime.strptime(ev['deadline_time'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    return dict(
        pulled_at=now.isoformat(timespec='seconds'),
        pulled_local=now.astimezone(CAIRO).strftime('%d %b %Y, %H:%M') + ' EET',
        pulled_short=now.astimezone(CAIRO).strftime('%d %b %H:%M') + ' EET',
        deadline_utc=dl.isoformat(timespec='seconds').replace('+00:00', 'Z'),
        deadline_local=dl.astimezone(CAIRO).strftime('%a %d %b, %H:%M') + ' EET')


# ---------------------------------------------------------------- dream team
def photo_uri(code, offline=False):
    """The player's FPL cut-out as a data URI, or None when there is no photo to have.

    Photos are a bonus, not a requirement: some players have none published at that path and the
    CDN answers 403 for them, so a miss falls back to initials on the club colour rather than
    stopping the rebuild.
    """
    os.makedirs(PHOTO_DIR, exist_ok=True)
    path = os.path.join(PHOTO_DIR, 'p%d.webp' % code)
    if os.path.exists(path + '.none'):        # remembered miss: no photo published for this player
        return None
    if not os.path.exists(path):
        if offline:
            return None
        for attempt in range(2):
            try:
                req = urllib.request.Request(PHOTO_API % code,
                                             headers={'User-Agent': UA, 'Accept': 'image/*',
                                                      'Referer': 'https://fantasy.premierleague.com/'})
                raw = urllib.request.urlopen(req, timeout=20).read()
                im = Image.open(io.BytesIO(raw)).convert('RGBA')
                im.thumbnail((110, 140), Image.LANCZOS)
                im.save(path, 'WEBP', quality=88, method=6)
                break
            except Exception:                                       # noqa: BLE001
                if attempt == 1:
                    open(path + '.none', 'w').close()
                    return None
                time.sleep(0.6)
        if not os.path.exists(path):
            return None
    return 'data:image/webp;base64,' + base64.b64encode(open(path, 'rb').read()).decode()


def _milp_squad(d, xp, price):
    n = len(d)
    A, lb, ub = [], [], []
    for pos, k in SQUAD_RULE.items():
        r = np.zeros(n)
        r[(d.p == pos).values] = 1
        A.append(r); lb.append(k); ub.append(k)
    for club in d.t.unique():
        r = np.zeros(n)
        r[(d.t == club).values] = 1
        A.append(r); lb.append(-np.inf); ub.append(3)
    A.append(np.asarray(price, float)); lb.append(-np.inf); ub.append(1000)
    res = milp(c=-np.asarray(xp, float), constraints=LinearConstraint(np.array(A), lb, ub),
               integrality=np.ones(n), bounds=Bounds(0, 1))
    if not res.success:
        raise RuntimeError('dream team: ' + res.message)
    return res.x > 0.5


def _milp_xi(s, xp):
    n = len(s)
    A, lb, ub = [np.ones(n)], [11], [11]
    for pos in SQUAD_RULE:
        r = np.zeros(n)
        r[(s.p == pos).values] = 1
        A.append(r); lb.append(XI_MIN[pos]); ub.append(XI_MAX[pos])
    res = milp(c=-np.asarray(xp, float), constraints=LinearConstraint(np.array(A), lb, ub),
               integrality=np.ones(n), bounds=Bounds(0, 1))
    if not res.success:
        raise RuntimeError('dream eleven: ' + res.message)
    return res.x > 0.5


def dream_team(players, offline=False):
    """The model's dream team: a legal fifteen by expected points, the best eleven of it, a captain."""
    import pandas as pd
    d = pd.DataFrame([dict(i=p['i'], n=p['n'], p=p['p'], t=p['t'], pr=p['pr'], ep=p['ep'],
                           o=p.get('o'), ha=p.get('ha'), df=p.get('df')) for p in players])
    d = d[d.ep.notna()].reset_index(drop=True)
    price = np.round(d.pr.values * 10).astype(int)
    s = d[_milp_squad(d, d.ep.values, price)].reset_index(drop=True)
    mask = _milp_xi(s, s.ep.values)
    xi = s[mask].sort_values('ep', ascending=False).reset_index(drop=True)
    bench = s[~mask].sort_values('ep', ascending=False).reset_index(drop=True)
    counts = {pos: int((xi.p == pos).sum()) for pos in ('DEF', 'MID', 'FWD')}

    def pack(r):
        col, txt = CLUB.get(r.t, ('#3a3f6b', '#fff'))
        return dict(i=int(r.i), n=r.n, p=r.p, t=r.t, ep=round(float(r.ep), 2), o=r.o, ha=r.ha,
                    col=col, txt=txt, df=(None if pd.isna(r.df) else int(r.df)))

    return dict(xi=[pack(r) for r in xi.itertuples()], bench=[pack(r) for r in bench.itertuples()],
                cap=int(xi.iloc[0].i), cap_name=xi.iloc[0].n,
                xp11=round(float(xi.ep.sum()), 2), xp_cap=round(float(xi.ep.sum() + xi.iloc[0].ep), 2),
                formation='%d-%d-%d' % (counts['DEF'], counts['MID'], counts['FWD']),
                spend=round(float(s.pr.sum()), 1))


# ------------------------------------------------------------------ payload
def rebuild_payload(payload, bs, gw, src='live', fixtures=None):
    flag = {e['id']: (e['status'], e['chance_of_playing_next_round'], e['news'] or '') for e in bs['elements']}
    sig = lambda x: 1 / (1 + np.exp(-x))
    for p in payload['players']:
        st, ch, note = flag.get(p['i'], ('?', None, ''))
        c = availability_chance(st, ch)
        p['st'] = st
        p['news'] = note
        p['av'] = c
        if c == 1.0:                     # no flag: leave the shipped numbers exactly as they are
            p['ep_old'] = p['ep']
            p['em_old'] = p['em']
            continue
        p_play = sig(A_PLAY * p['em'] + B_PLAY)
        rest = p['epb'][1] + p['epb'][2] + p['epb'][3] + p['epb'][4]
        em2, play2, p60_2, ep2 = adjust(p['em'], p_play, p['p60'], rest, st, ch)
        ratio = play2 / p_play if p_play > 1e-9 else c
        p['ep_old'] = p['ep']
        p['ep'] = round(ep2, 3)
        p['epb'] = [round(play2 + p60_2, 3), round(p['epb'][1] * ratio, 3), round(p['epb'][2] * ratio, 3),
                    round(p['epb'][3] * ratio, 3), round(p['epb'][4] * ratio, 3)]
        p['em_old'] = p['em']
        p['em'] = round(em2, 1)

    news, unavail = team_news(bs, None)
    payload['meta']['team_news'] = dict(teams=news, unavail=unavail, cached=(src == 'cache'), **stamp(bs, gw))
    payload['meta']['team_news']['source'] = (
        'The FPL API official news field per player (status, chance of playing, note). '
        'Not a manager quote and not taken from any press conference.')

    payload['meta']['team_short'] = {t['name']: t['short_name'] for t in bs['teams']}
    if fixtures:
        wave, gws, scale = fixture_wave(payload, bs, fixtures, gw)
        payload['meta']['wave'] = dict(
            gws=gws, teams=wave, cuts=scale,
            note=('Difficulty is this model\'s own: the expected points it gives an average starter of a '
                  'position in that fixture, against the same player in an average fixture, cut at fixed '
                  'points from the spread of the whole season. 1 is the easiest tenth of fixtures, 5 the '
                  'hardest tenth. The opponent and the home or away is the FPL fixture list.'))
        for p in payload['players']:
            rows = wave.get(p['t']) or []
            if not rows:
                continue
            p['df'] = rows[0]['d'].get(p['p'], rows[0]['dd'])
            p['d5'] = round(sum(r['d'].get(p['p'], r['dd']) for r in rows) / len(rows), 1)
    return payload


# ---------------------------------------------------------------- projected weeks
PRED = '/workspace/fpl/pred_gw%d.csv'
FUTURE_GWS = (18, 19, 20)


def _poisson_match(lh, la):
    """Win/draw/away and the most likely scoreline from the two expected goals."""
    from scipy.stats import poisson
    n = 13
    J = np.outer(poisson.pmf(np.arange(n), lh), poisson.pmf(np.arange(n), la))
    i, j = np.unravel_index(int(np.argmax(J)), J.shape)
    return dict(p_home_win=round(float(np.tril(J, -1).sum()), 3),
                p_draw=round(float(np.trace(J)), 3),
                p_away_win=round(float(np.triu(J, 1).sum()), 3),
                most_likely_scoreline='%d-%d' % (i, j),
                most_likely_scoreline_probability=round(float(J[i, j]), 4))


def bonus_offsets(payload):
    """epbon - ep by position: the card's own level correction for bonus points."""
    import pandas as pd
    d = pd.DataFrame([dict(p=p['p'], b=p.get('epbon'), e=p.get('ep')) for p in payload['players']]).dropna()
    d['off'] = d.b - d.e
    return {k: float(v) for k, v in d.groupby('p').off.median().items()}


def future_weeks(payload, bs, fixtures, codes, weeks=FUTURE_GWS, offline=False):
    """Project the gameweeks after the next deadline with the card's own model.

    Same model, same information: every result up to the last played gameweek and today's
    official injury flags. Only the fixtures change. Nothing here is team news, because the
    FPL API does not publish it before each deadline.
    """
    import pandas as pd
    have = [t for t in weeks if os.path.exists(PRED % t)]
    if not have:
        print('future weeks skipped: no prediction cache (run /workspace/fpl/future.py)')
        return []
    names = {t['id']: t['name'] for t in bs['teams']}
    flag = {e['id']: (e['status'], e['chance_of_playing_next_round'], e['news'] or '')
            for e in bs['elements']}
    ratings = {t['t']: {'att': t['att'], 'def': t['def']} for t in payload['teams']}
    sig = lambda x: 1 / (1 + np.exp(-x))
    base = {p['i']: p for p in payload['players']}
    offs = bonus_offsets(payload)
    last_played = max(h['gw'] for h in payload['history'])

    def _avail(epb, em, p60, st, ch):
        av = availability_chance(st, ch)
        if av >= 1.0:
            return epb, em, av
        p_play = sig(A_PLAY * em + B_PLAY)
        em2, play2, p60_2, ep2 = adjust(em, p_play, p60, sum(epb[1:]), st, ch)
        ratio = play2 / p_play if p_play > 1e-9 else av
        return ([round(play2 + p60_2, 3)] + [round(x * ratio, 3) for x in epb[1:]], round(em2, 1), av)

    # Anchor each player to the shipped gameweek-17 number, so a change from one gameweek to the
    # next is the fixture and not the difference between the shipped model and this re-run of it.
    anchor = {}
    p17 = pd.read_csv(PRED % 17).set_index('player_id')
    for pid, r in p17.iterrows():
        src = base.get(int(pid))
        if src is None:
            continue
        st, ch, _ = flag.get(int(pid), ('?', None, ''))
        epb17 = [float(r.appearance), float(r.goals_pts), float(r.assists_pts),
                 float(r.cs_pts), float(r.gc_pts)]
        epb17, _, _ = _avail(epb17, float(r.exp_minutes), float(r.p60), st, ch)
        ref = sum(epb17)
        anchor[int(pid)] = 1.0 if ref < 0.01 else float(np.clip(float(src['ep']) / ref, 0.80, 1.25))

    out = []
    for t in have:
        P = pd.read_csv(PRED % t).set_index('player_id')
        wave, gws, _ = fixture_wave(payload, bs, fixtures, t)
        players = []
        for pid, r in P.iterrows():
            src = base.get(int(pid))
            if src is None:
                continue
            p = dict(src)
            p['o'], p['ha'] = r.opponent, ('home' if r.home else 'away')
            p['em'], p['em_old'] = round(float(r.exp_minutes), 1), round(float(r.exp_minutes), 1)
            p['p60'] = round(float(r.p60), 3)
            p['pg'] = round(float(r.p_goal), 4)
            p['pa'] = round(float(r.p_assist), 4)
            p['pga'] = round(float(p['pg'] + p['pa'] - p['pg'] * p['pa']), 4)
            p['lam'] = round(float(r.lam_team), 2)
            p['eg'] = round(float(r.expected_goals), 3)
            p['cs'] = round(float(r.clean_sheet), 4)
            p['df'] = int(r.team_difficulty)
            epb = [float(r.appearance), float(r.goals_pts), float(r.assists_pts),
                   float(r.cs_pts), float(r.gc_pts)]
            st, ch, note = flag.get(int(pid), ('?', None, ''))
            p['st'], p['news'], p['av'] = st, note, availability_chance(st, ch)
            epb, em2, _ = _avail(epb, p['em'], p['p60'], st, ch)
            p['em'] = round(em2, 1)
            k = anchor.get(int(pid), 1.0)
            epb = [round(x * k, 3) for x in epb]
            p['epb'] = epb
            p['ep'] = round(sum(epb), 3)
            p['ep_old'] = p['ep']
            p['epbon'] = round(p['ep'] + offs.get(p['p'], 0.0), 3)
            rows = wave.get(p['t']) or []
            if rows:
                p['df'] = rows[0]['d'].get(p['p'], rows[0]['dd'])
                p['d5'] = round(sum(x['d'].get(p['p'], x['dd']) for x in rows) / len(rows), 1)
            players.append(p)
        lam_team = P.groupby('team').lam_team.first().to_dict()
        matches = []
        for f in fixtures:
            if f.get('event') != t:
                continue
            h, a = names.get(f['team_h']), names.get(f['team_a'])
            if h is None or a is None:
                continue
            lh, la = float(lam_team.get(h, 0.0)), float(lam_team.get(a, 0.0))
            m = dict(fixture_id=f['id'], kickoff_utc=f['kickoff_time'],
                     home_team=h, away_team=a,
                     expected_goals_home=round(lh, 3), expected_goals_away=round(la, 3),
                     p_home_clean_sheet=round(float(np.exp(-la)), 4),
                     p_away_clean_sheet=round(float(np.exp(-lh)), 4),
                     hr=ratings.get(h, {}), ar=ratings.get(a, {}))
            m.update(_poisson_match(lh, la))
            matches.append(m)
        matches.sort(key=lambda m: m['kickoff_utc'])
        fixture_tilt(players)
        dream = dream_team(players, offline=True)
        shots = 0
        for row in dream['xi'] + dream['bench']:
            row['img'] = photo_uri(codes[row['i']], offline=offline)
            shots += 1 if row['img'] else 0
        dream.update(gw=t, cached=True)
        days = sorted(datetime.strptime(m['kickoff_utc'], '%Y-%m-%dT%H:%M:%SZ')
                      .replace(tzinfo=timezone.utc).astimezone(CAIRO).strftime('%Y-%m-%d')
                      for m in matches)
        st = stamp(bs, t)
        note = ('Only the fixtures change between then and now, so treat this as weaker than the next '
                'gameweek and expect it to move once that week' + "'" + 's news lands.')
        out.append(dict(gw=t, start=days[0], end=days[-1], players=players, matches=matches,
                        wave=dict(gws=gws, teams=wave), dream=dream, team_news=None,
                        deadline_local=st['deadline_local'], deadline_utc=st['deadline_utc'],
                        note=note, photos=shots))
        print('projected gw%d: %d players | %d matches | dream %s, xPts %.2f, photos %d/15'
              % (t, len(players), len(matches), dream['formation'], dream['xp11'], shots))
    return out


# ------------------------------------------------------------------ page patches
CSS = r"""
/* ---------------- team news ---------------- */
.tnb{display:flex;flex-wrap:wrap;gap:6px 20px;align-items:baseline;justify-content:space-between;
  margin:0 0 8px;padding:11px 14px;border-radius:13px;border:1px solid #ddd4fb;
  background:linear-gradient(96deg,#f6f2ff 0%,#fdfdff 70%);font-size:12.5px;color:var(--ink-soft)}
.tnb .lab{font-size:10px;font-weight:800;letter-spacing:.09em;text-transform:uppercase;color:#6b4bd6;margin-right:7px}
.tnb b{color:var(--ink);font-variant-numeric:tabular-nums}
.tnb .age{font-weight:800;color:#6b4bd6;font-variant-numeric:tabular-nums}
.tnb .left{font-weight:800;color:var(--ink);font-variant-numeric:tabular-nums}
.tnbsrc{margin:0 0 14px;font-size:11.5px;color:var(--muted)}
.tn{margin-top:12px;padding-top:11px;border-top:1px dashed var(--line);display:grid;gap:9px;text-align:left;min-width:0}
.tnh{display:flex;justify-content:space-between;align-items:baseline;gap:4px 10px;flex-wrap:wrap}
.tnlabel{font-size:9.5px;font-weight:800;letter-spacing:.09em;text-transform:uppercase;color:var(--muted)}
.tnstamp{font-size:10px;font-weight:700;color:var(--muted);font-variant-numeric:tabular-nums;text-align:right;margin-left:auto}
.tnagec{font-weight:800;color:#6b4bd6}
.tnside{display:grid;gap:5px;min-width:0}
.tnt{display:flex;justify-content:space-between;align-items:baseline;gap:2px 10px;flex-wrap:wrap;min-width:0}
.tnn{font-size:12px;font-weight:800;color:var(--ink);min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tnc{font-size:10.5px;font-weight:700;color:var(--muted)}
.tnrow{display:grid;grid-template-columns:30px minmax(0,1fr) auto;column-gap:8px;align-items:baseline;
  font-size:12.5px;line-height:1.3;padding:1px 0;min-width:0}
.tnp{font-size:9px;font-weight:800;letter-spacing:.03em;color:var(--muted);background:var(--field);
  border:1px solid var(--line);border-radius:5px;padding:1px 0;text-align:center}
.tnm{font-weight:700;color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.tns{font-size:9px;font-weight:800;letter-spacing:.04em;text-transform:uppercase;padding:2px 7px;
  border-radius:999px;white-space:nowrap;justify-self:end}
.tns.i{color:#9d1f36;background:#fdecef}
.tns.s{color:#8a4b00;background:#fff2df}
.tns.d{color:#6d4c00;background:#fdf5dc}
.tns.n{color:#565b6c;background:#eceef5}
.tnnote{grid-column:1/-1;color:var(--muted);font-size:11px;margin:0 0 2px 38px}
.tnempty{font-size:11.5px;color:var(--muted)}
/* collapsed card: counts only, one line a side */
.tnz{margin-top:11px;padding-top:9px;border-top:1px dashed var(--line);display:grid;gap:2px;text-align:left;min-width:0}
.tnzt{display:flex;justify-content:space-between;align-items:baseline;gap:1px 10px;font-size:12px;line-height:1.35;min-width:0}
.tnzn{font-weight:800;color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.tnzc{font-size:10.5px;font-weight:700;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
.tnzc i{font-style:normal;color:#9d1f36}
.tnzu{font-size:10.5px;color:var(--muted);line-height:1.3;margin:0 0 2px}
.tnz1{font-size:11.5px;color:var(--muted)}
@media (min-width:821px){
  .mcard.open .tnrow{grid-template-columns:30px 150px 108px minmax(0,1fr)}
  .mcard.open .tnnote{grid-column:auto;margin:0}
}

/* ---------------- fixture difficulty + wave ---------------- */
.dch{display:inline-flex;align-items:center;justify-content:center;min-width:20px;height:19px;padding:0 5px;
  border-radius:6px;font-size:11px;font-weight:800;font-variant-numeric:tabular-nums}
.dch.d1{color:#0f6b46;background:#e3f6ec}
.dch.d2{color:#3d6b1f;background:#eef7e0}
.dch.d3{color:#5c5f6b;background:#eceef5}
.dch.d4{color:#8a4b00;background:#fff2df}
.dch.d5{color:#9d1f36;background:#fdecef}
.chip.dfx{font-variant-numeric:tabular-nums}
.chip.dfx.d1{color:#0f6b46;background:#e3f6ec;border-color:#c8ecdc}
.chip.dfx.d2{color:#3d6b1f;background:#eef7e0;border-color:#dcecc4}
.chip.dfx.d3{color:#5c5f6b;background:#eceef5;border-color:#dfe2ec}
.chip.dfx.d4{color:#8a4b00;background:#fff2df;border-color:#f3ddb8}
.chip.dfx.d5{color:#9d1f36;background:#fdecef;border-color:#f8d3da}
.nx{display:flex;align-items:center;gap:5px;justify-content:flex-end;min-width:0}
.nxo{font-size:10.5px;font-weight:700;color:var(--muted);white-space:nowrap}
.wstrip{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px;margin:13px 0 4px}
.wcell{border:1px solid var(--line);border-radius:9px;padding:5px 7px;background:var(--field);display:grid;gap:3px;min-width:0}
.tbl.wave .wcell{display:flex;align-items:center;justify-content:space-between;gap:5px}
.whdr{font-size:9.5px;font-weight:800;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);text-align:right}
.wtop{display:flex;justify-content:space-between;align-items:center;gap:4px}
.wgw{font-size:9.5px;font-weight:800;letter-spacing:.05em;color:var(--muted)}
.wopp{font-size:11.5px;font-weight:800;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.wha{font-weight:700;color:var(--muted);font-size:10px}
.wgrid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px;min-width:0}
.tbl.wave .thead,.tbl.wave .trow{grid-template-columns:minmax(150px,1fr) minmax(0,2.7fr);align-items:center}
.tbl.wave .thead > :nth-child(2){text-align:left}
.wlegend{display:flex;gap:14px;flex-wrap:wrap;font-size:11.5px;color:var(--muted);margin:0 0 12px}
.wlegend span{display:inline-flex;align-items:center;gap:5px}
@media (min-width:821px){
  .tbl.picks .thead,.tbl.picks .trow{grid-template-columns:44px minmax(0,1fr) 78px 88px 82px 68px 76px}
  .tbl.picks.hasform .thead,.tbl.picks.hasform .trow{grid-template-columns:44px minmax(0,1fr) 74px 84px 78px 64px 66px 74px}
}
@media (max-width:820px){
  .tbl.picks .thead,.tbl.picks .trow{grid-template-columns:26px 1fr 44px 46px 46px}
  .tbl.picks.hasform .thead,.tbl.picks.hasform .trow{grid-template-columns:22px 1fr 40px 44px 42px 44px}
  .tbl.picks .cellv.fm,.tbl.picks .thead .shdr.stack{display:none}
  .tbl.wave .thead{display:none}
  .tbl.wave .trow{grid-template-columns:1fr;gap:8px}
  .wgrid{grid-template-columns:repeat(5,minmax(0,1fr));gap:4px}
  .tbl.wave .wcell{display:grid;gap:2px;justify-items:start;padding:4px 5px}
  .tbl.wave .wopp{font-size:10px;overflow:visible;text-overflow:clip}
  .tbl.wave .dch{min-width:18px;height:17px;font-size:10px}
  .wcell{padding:4px 5px}
  .wopp{font-size:10.5px}
  .wstrip{grid-template-columns:repeat(5,minmax(0,1fr));gap:4px}
  .wstrip .wcell{padding:4px 4px}
}

/* ---------------- dream team pitch ---------------- */
.dt{background:linear-gradient(180deg,#1d2a6e 0%,#2b3a94 45%,#3a2f8f 100%);border-radius:20px;padding:22px 18px 18px;color:#fff}
.dth{text-align:center}
.dtk{font-size:10.5px;font-weight:800;letter-spacing:.18em;text-transform:uppercase;color:#b9c4ff}
.dtt{font-size:30px;font-weight:900;letter-spacing:.08em;margin:4px 0 10px;text-transform:uppercase}
.dtp{display:inline-block;border:1px solid rgba(255,255,255,.5);border-radius:999px;padding:4px 14px;font-size:10px;font-weight:800;letter-spacing:.16em;text-transform:uppercase}
.dtn{font-size:12px;color:#ccd4ff;margin:12px 0 16px;text-align:center}
.pitch{position:relative;border-radius:16px;padding:34px 10px 26px;background:linear-gradient(180deg,#3f86d6,#5aa0e8);overflow:hidden;display:flex;flex-direction:column;gap:26px}
.plines{position:absolute;inset:0;width:100%;height:100%;opacity:.7}
.prow{position:relative;display:flex;justify-content:center;align-items:flex-end;gap:10px;margin:0}
.prow:last-child{margin-bottom:0}
.pcard{position:relative;width:120px;flex:0 0 auto}
.pcard .xp{position:absolute;top:-13px;left:50%;transform:translateX(-50%);background:#fff;color:#1b2350;border-radius:999px;padding:2px 9px;font-size:10px;font-weight:800;white-space:nowrap;box-shadow:0 2px 6px rgba(10,20,60,.25);z-index:2}
.pcard .xp i{font-style:normal;font-weight:700;color:#5c6480}
.pcard .ph{height:88px;display:flex;align-items:flex-end;justify-content:center;border-radius:9px 9px 0 0;overflow:hidden}
.pcard .ph img{height:92px;width:auto;display:block}
.pcard .ini{font-size:20px;font-weight:900;letter-spacing:.08em;padding-bottom:16px;opacity:.9}
.pcard .nm{background:#fff;color:#141a33;font-size:11.5px;font-weight:800;padding:4px 5px;text-align:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pcard .tm{font-size:9.5px;font-weight:800;padding:3px 5px;text-align:center;border-radius:0 0 9px 9px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.capb{position:absolute;left:-6px;bottom:26px;width:20px;height:20px;border-radius:50%;background:#f5c542;color:#3a2a00;font-size:11px;font-weight:900;display:flex;align-items:center;justify-content:center;box-shadow:0 1px 4px rgba(0,0,0,.3)}
.bench{margin-top:18px;background:rgba(255,255,255,.10);border-radius:14px;padding:12px 14px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.blabel{font-size:10px;font-weight:800;letter-spacing:.16em;text-transform:uppercase;color:#c3ccff}
.brow{display:flex;gap:8px;flex-wrap:wrap;flex:1}
.brow .pcard{width:112px}
.brow .pcard .ph{display:none}
.brow .pcard .nm{border-radius:8px 8px 0 0}
.brow .pcard .tm{border-radius:0 0 8px 8px}
.dtot{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:18px;background:#fff;border-radius:16px;padding:18px 20px;color:#141a33;text-align:center}
.dtot .k{font-size:10px;font-weight:800;letter-spacing:.16em;text-transform:uppercase;color:#6b7192}
.dtot .v{font-size:30px;font-weight:900;margin-top:4px}
.dtot .s{font-size:11px;color:#6b7192;margin-top:2px}
.dnote{text-align:center;font-size:11.5px;color:#ccd4ff;margin:12px 0 0}
@media (max-width:820px){
  .dt{padding:16px 12px 14px;border-radius:16px}
  .dtt{font-size:22px}
  .pitch{padding:24px 6px 16px;gap:14px}
  .prow{gap:5px}
  .pcard{width:60px}
  .pcard .ph{height:56px}
  .pcard .ph img{height:58px}
  .pcard .ini{font-size:13px;padding-bottom:8px}
  .pcard .nm{font-size:9px;padding:2px 3px;white-space:normal;line-height:1.12;height:23px;display:flex;align-items:center;justify-content:center;overflow:hidden}
  .pcard .tm{font-size:7.5px;padding:2px 3px}
  .pcard .xp{font-size:8px;padding:1px 5px;top:-10px}
  .capb{width:15px;height:15px;font-size:9px;left:-4px;bottom:20px}
  .brow .pcard{width:56px}
  .bench{gap:6px;padding:10px}
  .blabel{width:100%}
  .dtot{padding:14px}
  .dtot .v{font-size:24px}
}
"""

JS = r"""
/* ---------------- team news ---------------- */
function tnHuman(ms){
  if (ms < 0) ms = 0;
  var m = Math.floor(ms / 60000), h = Math.floor(m / 60), d = Math.floor(h / 24);
  if (d > 0) return d + "d " + (h % 24) + "h";
  if (h > 0) return h + "h " + (m % 60) + "m";
  return m + "m";
}
function tnTick(){
  var N = M.team_news;
  if (!N) return;
  var now = Date.now();
  var age = document.getElementById("tnage");
  var left = document.getElementById("tnleft");
  var a = "(" + tnHuman(now - new Date(N.pulled_at).getTime()) + " old)";
  if (age) age.textContent = a;
  var all = document.querySelectorAll(".tnagec");
  for (var i = 0; i < all.length; i++) all[i].textContent = a;
  if (left){
    var ms = new Date(N.deadline_utc).getTime() - now;
    left.textContent = ms > 0 ? tnHuman(ms) + " left" : "deadline passed";
  }
}
function newsBannerHTML(){  var N = M.team_news;
  if (!N) return "";
  return '<div class="tnb"><div><span class="lab">Team news</span>flags pulled <b>' + esc(N.pulled_local) +
    '</b> <span class="age" id="tnage"></span>' + (N.cached ? ' <b>(cached snapshot, not a live pull)</b>' : '') + '</div>' +
    '<div>gameweek deadline <b>' + esc(N.deadline_local) + '</b> <span class="left" id="tnleft"></span></div></div>' +
    '<p class="tnbsrc">Status, chance of playing and the note are the FPL API\'s own news field for each player: ' +
    'the official flag, not a manager quote. Flags move in the last day before a deadline, so check the age above.</p>';
}
function tnCounts(rows){
  if (!rows.length) return "no flags";
  var nOut = rows.filter(function(r){ return r.st !== "d"; }).length;
  var nDbt = rows.length - nOut;
  return (nOut ? '<i>' + nOut + ' out</i>' : '') + (nOut && nDbt ? ' \u00b7 ' : '') +
         (nDbt ? '<i>' + nDbt + ' doubtful</i>' : '');
}
function newsCompact(m){
  var N = M.team_news;
  if (!N || !N.teams) return (typeof isUp === "function" && isUp() && state.gw !== FCAST[0]
    ? '<div class="tnz"><div class="tnz1">Team news for this gameweek is not published yet.</div></div>' : "");
  var sides = [m.home_team, m.away_team];
  var any = sides.some(function(t){ return (N.teams[t] || []).length; });
  if (!any) return '<div class="tnz"><div class="tnz1">No team news flags for either side.</div></div>';
  var out = '<div class="tnz">';
  sides.forEach(function(t){
    var rows = N.teams[t] || [];
    out += '<div class="tnzt"><span class="tnzn">' + esc(t) + '</span>' +
      '<span class="tnzc">' + tnCounts(rows) + '</span></div>';
    if (N.unavail && N.unavail[t]){
      out += '<div class="tnzu">' + N.unavail[t] + ' more unavailable (on loan or left the club).</div>';
    }
  });
  return out + '</div>';
}
function newsHTML(m, open){
  var N = M.team_news;
  if (!N || !N.teams) return (typeof isUp === "function" && isUp() && state.gw !== FCAST[0]
    ? '<div class="tnz"><div class="tnz1">Team news for this gameweek is not published yet.</div></div>' : "");
  if (!open) return newsCompact(m);
  var out = '<div class="tn"><div class="tnh"><span class="tnlabel">Team news</span>' +
    '<span class="tnstamp">pulled ' + esc(N.pulled_short) + ' <span class="tnagec"></span></span></div>';
  [m.home_team, m.away_team].forEach(function(t){
    var rows = N.teams[t] || [];
    var nOut = rows.filter(function(r){ return r.st !== "d"; }).length;
    var nDbt = rows.length - nOut;
    var cnt = rows.length ? (nOut + " out" + (nDbt ? " \u00b7 " + nDbt + " doubtful" : "")) : "";
    out += '<div class="tnside"><div class="tnt"><span class="tnn">' + esc(t) + '</span>' +
      '<span class="tnc">' + cnt + '</span></div>';
    if (!rows.length){
      out += '<div class="tnempty">No players flagged.</div>';
    } else {
      rows.forEach(function(r){
        out += '<div class="tnrow"><span class="tnp">' + esc(r.p) + '</span>' +
          '<span class="tnm">' + esc(r.n) + '</span>' +
          '<span class="tns ' + esc(r.st) + '">' + esc(r.lab) + '</span>' +
          (r.note ? '<span class="tnnote">' + esc(r.note) + '</span>' : '') + '</div>';
      });
    }
    if (N.unavail && N.unavail[t]){
      out += '<div class="tnempty">' + N.unavail[t] + ' more unavailable (on loan or left the club).</div>';
    }
    out += '</div>';
  });
  return out + '</div>';
}
/* ---------------- fixture difficulty + wave ---------------- */
function tcode(name){ return (M.team_short && M.team_short[name]) || initials(name); }
function dcls(v){ return "d" + Math.max(1, Math.min(5, Math.round(v))); }
function dchip(v){ return '<span class="dch ' + dcls(v) + '">' + Math.round(v) + '</span>'; }
function waveFor(team){
  var W = M.wave;
  return (W && W.teams && W.teams[team]) ? W.teams[team] : [];
}
function nxCell(p){
  if (typeof p.df !== "number") return '<span class="nxo">\u2014</span>';
  return '<span class="nxo">' + esc(tcode(p.o)) + '</span>' + dchip(p.df);
}
function waveStrip(p){
  var rows = waveFor(p.t);
  if (!rows || !rows.length) return "";
  var cells = rows.map(function(x){
    var d = (x.d && x.d[p.p] !== undefined) ? x.d[p.p] : x.dd;
    return '<div class="wcell"><div class="wtop"><span class="wgw">GW' + x.gw + '</span>' + dchip(d) + '</div>' +
      '<div class="wopp">' + esc(tcode(x.opp)) + ' <span class="wha">' + (x.ha === "home" ? "H" : "A") + '</span></div></div>';
  }).join("");
  return '<div class="wstrip">' + cells + '</div>';
}
function dtCard(p, cap, bench){
  var rows = (bench ? '' : '<span class="xp">' + p2(p.ep) + ' <i>xPts</i></span>') +
    '<div class="ph" style="background:' + p.col + '">' + (p.img ? '<img src="' + p.img + '" alt="">' : '<span class="ini" style="color:' + p.txt + '">' + esc(initials(p.n)) + '</span>') + '</div>' +
    '<div class="nm">' + esc(p.n) + (cap ? ' (c)' : '') + '</div>' +
    '<div class="tm" style="background:' + p.col + ';color:' + p.txt + '">' + esc(tcode(p.t)) + ' \u00b7 ' + esc(tcode(p.o)) + ' (' + (p.ha === "home" ? "H" : "A") + ')</div>' +
    (cap ? '<span class="capb">C</span>' : '');
  return '<div class="pcard">' + rows + '</div>';
}
function dreamCard(){
  var D = M.dream;
  if (!D || !D.xi) return "";
  // only on the gameweek the XI was built for: a past or future week must not show it
  if (typeof state !== "undefined" && state && state.gw !== D.gw) return "";
  var order = ["GKP", "DEF", "MID", "FWD"];
  var pitch = order.map(function(pos){
    var row = D.xi.filter(function(p){ return p.p === pos; });
    if (!row.length) return "";
    return '<div class="prow ' + pos.toLowerCase() + '">' + row.map(function(p){ return dtCard(p, p.i === D.cap); }).join("") + '</div>';
  }).join("");
  var bench = D.bench.map(function(p){ return dtCard(p, false, true); }).join("");
  return '<section class="card dt">' +
    '<div class="dth"><div class="dtk">Gameweek ' + D.gw + '</div><div class="dtt">Instinct</div><span class="dtp">Model XI</span></div>' +
    '<p class="dtn">The number on each card is the model\u2019s expected points (xPts), not an actual score.</p>' +
    '<div class="pitch"><svg class="plines" viewBox="0 0 100 120" preserveAspectRatio="none" aria-hidden="true">' +
      '<rect x="1" y="1" width="98" height="118" fill="none" stroke="#fff" stroke-width="0.6"></rect>' +
      '<line x1="1" y1="60" x2="99" y2="60" stroke="#fff" stroke-width="0.6"></line>' +
      '<circle cx="50" cy="60" r="12" fill="none" stroke="#fff" stroke-width="0.6"></circle>' +
      '<rect x="30" y="1" width="40" height="12" fill="none" stroke="#fff" stroke-width="0.6"></rect>' +
      '<rect x="30" y="107" width="40" height="12" fill="none" stroke="#fff" stroke-width="0.6"></rect>' +
    '</svg>' + pitch + '</div>' +
    '<div class="bench"><span class="blabel">Bench</span><div class="brow">' + bench + '</div></div>' +
    '<div class="dtot"><div><div class="k">Eleven</div><div class="v">' + p2(D.xp11) + '</div><div class="s">model xPts, ' + D.formation + '</div></div>' +
    '<div><div class="k">With captain</div><div class="v">' + p2(D.xp_cap) + '</div><div class="s">' + esc(D.cap_name) + ' doubled</div></div></div>' +
    '<p class="dnote">Model estimates, not a prediction. \u00a3' + D.spend.toFixed(1) + 'm of the 100.0 budget.</p>' +
  '</section>';
}
function waveCard(){
  var W = M.wave;
  if (!W || !W.teams) return "";
  var mean = function(t){
    var rows = W.teams[t];
    return rows.reduce(function(a,x){ return a + x.dd; }, 0) / rows.length;
  };
  var teams = Object.keys(W.teams).sort(function(a,b){ var d = mean(a) - mean(b); return d !== 0 ? d : a.localeCompare(b); });
  var rows = teams.map(function(t){
    var cells = W.teams[t].map(function(x){
      return '<div class="wcell"><span class="wopp">' + esc(tcode(x.opp)) + ' <span class="wha">' + (x.ha === "home" ? "H" : "A") + '</span></span>' + dchip(x.dd) + '</div>';
    }).join("");
    return '<div class="trow"><div class="tname"><span class="badge" aria-hidden="true">' + esc(initials(t)) + '</span><span>' + esc(t) + '</span></div>' +
      '<div class="wgrid">' + cells + '</div></div>';
  }).join("");
  var gh = '<div class="wgrid">' + W.gws.map(function(g){ return '<div class="whdr">GW' + g + '</div>'; }).join("") + '</div>';
  var thead = '<div class="thead"><div>Team</div>' + gh + '</div>';
  var legend = '<div class="wlegend"><span>' + dchip(1) + ' easiest</span><span>' + dchip(3) + ' average</span><span>' + dchip(5) + ' hardest</span><span>H home \u00b7 A away</span></div>';
  return '<section class="card"><div class="card-head"><h2>Next ' + W.gws.length + ' gameweeks</h2>' +
    '<span class="chip">sorted by the easiest run</span></div>' +
    '<p class="note" style="margin-top:0;margin-bottom:12px">Every team\u2019s next ' + W.gws.length + ' fixtures, in gameweek order. ' +
    'The number is this model\u2019s difficulty for an average starter: 1 is the easiest tenth of the season\u2019s fixtures and 5 the hardest tenth, ' +
    'cut from the spread of all 380 matches at this model\u2019s own ratings. It is not FPL\u2019s own difficulty rating, and it is the average across the four positions; ' +
    'the Player tab shows the rating for his own position.</p>' + legend +
    '<div class="tbl wave">' + thead + rows + '</div>' +
    '<p class="teamfoot">Sorted by the average difficulty of the run, easiest first. The rating comes from the expected goals this model gives each side ' +
    'in the fixture, so it moves when the ratings move, and it says nothing about rotation, injuries or who actually starts: read it next to the team news.</p></section>';
}
"""


THEME_CSS = r'''
/* ================= myPremierLeague skin: dark hero, light page ================= */
:root{
  --page:#f6f4fb; --card:#ffffff; --ink:#1b0d26; --ink-soft:#42304f; --muted:#6d6382;
  --line:#e7e2f1; --field:#f8f6fd;
  --shadow:0 18px 40px -30px rgba(55,0,60,.55);
  --good:#0a8f57; --good-bg:#e7f8ef;
  --bad:#c62b52; --bad-bg:#fdebf0;
  --tie:#8b8298;
  --c1:#4a0d5e; --c2:#6b1170; --c3:#37003c; --c4:#8b1a6a;
  --pl:#37003c; --pink:#ff2882; --green:#00ff87;
}
html{background:#f6f4fb}
body{
  background:
    radial-gradient(900px 420px at 85% -6%,rgba(255,40,130,.07) 0%,rgba(255,40,130,0) 60%),
    radial-gradient(760px 380px at 6% 0%,rgba(120,60,200,.06) 0%,rgba(120,60,200,0) 55%),
    #f6f4fb;
  color:var(--ink);
  font-family:"Helvetica Neue",Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
  font-size:15.5px;
}
body::after{content:"";display:block;height:7px;background:linear-gradient(90deg,#5b0f63 0%,#ff2882 38%,#ff8a3d 64%,#00ff87 100%)}

.hero{background:linear-gradient(168deg,#4d0a5e 0%,#37003c 48%,#210127 100%);color:#fff}
.hero::before{background:
  radial-gradient(95% 80% at 86% -18%,rgba(255,40,130,.42) 0%,rgba(255,40,130,0) 62%),
  radial-gradient(70% 60% at 6% -6%,rgba(0,255,135,.12) 0%,rgba(0,255,135,0) 58%)}
.hero::after{content:"";position:absolute;left:0;right:0;bottom:0;height:5px;
  background:linear-gradient(90deg,#5b0f63,#ff2882 40%,#ff8a3d 66%,#00ff87 100%)}
.hero-inner{max-width:1080px;padding:14px 20px 28px}
.heropix{display:flex;align-items:flex-end;justify-content:center;gap:2px;height:154px;margin:2px 0 14px;position:relative;
  -webkit-mask-image:linear-gradient(180deg,#000 72%,rgba(0,0,0,.45) 92%,transparent 100%);
  mask-image:linear-gradient(180deg,#000 72%,rgba(0,0,0,.45) 92%,transparent 100%)}
.heropix img{height:118px;width:auto;position:relative;z-index:1;
  filter:drop-shadow(0 14px 20px rgba(0,0,0,.45));margin:0 -6px}
.heropix img:nth-child(2),.heropix img:nth-child(4){height:136px;z-index:2}
.heropix img:nth-child(3){height:154px;z-index:3}
.heropix img:nth-child(1),.heropix img:nth-child(5){opacity:.96}
.tabs{border-radius:999px;border:1px solid rgba(255,255,255,.26);background:rgba(255,255,255,.06);padding:5px;gap:4px}
.tab{border-radius:999px;font-weight:700;font-size:14px;padding:9px 6px;color:#fff}
.tabs .tab{background:transparent}
.tabs .tab:hover{background:rgba(255,255,255,.10)}
.tabs .tab.active{background:#fff;color:#37003c;font-weight:800}
.brand .avatar{background:var(--pink);font-weight:800}
.brand .name{font-weight:800;color:#fff}
.brand .wordmark{font-size:clamp(26px,4.2vw,50px);font-weight:800;letter-spacing:-.04em;line-height:.98;color:#fff;margin:2px 0 3px}
.brand .sub{font-size:13px;color:rgba(255,255,255,.82)}
.brand{align-items:flex-start}
.gwstep{border-radius:999px;border-color:rgba(255,255,255,.34);background:rgba(255,255,255,.08);color:#fff}
.gwstep:hover{background:rgba(255,255,255,.18)}
.gwsel{border-radius:999px;background:rgba(255,255,255,.10);border-color:rgba(255,255,255,.26)}
.gwsel select{font-weight:700;color:#fff}
.gwsel select option{background:#37003c;color:#fff}
.rule{background:rgba(255,255,255,.14)}
.herooverline,.kicker{color:rgba(255,255,255,.72);letter-spacing:.14em;font-weight:700}
.stats .num{font-weight:800;letter-spacing:-.03em;color:#fff}
.stats .lbl{color:rgba(255,255,255,.75)}
#headline{font-weight:700;color:#fff}
.pill{border-radius:999px;border:1px solid rgba(255,255,255,.42);background:rgba(255,255,255,.06);font-weight:700;color:#fff}
.pill:hover{background:rgba(255,255,255,.14);border-color:#fff}
.card{background:#fff;border:1px solid var(--line);border-radius:22px;box-shadow:var(--shadow);color:var(--ink)}
.card-head h2{font-weight:800;color:var(--ink)}
.note,.teamfoot,.epnote,.dnote,.tnbsrc,.foot,.pagefoot{color:var(--muted)}
.chip{background:#f4effc;color:#5b2b8a;border:1px solid #e7dcfa;border-radius:999px}
.chip.ghost{background:#fff;color:var(--muted);border-color:var(--line)}
.seg{border-radius:999px;background:#f4f1fa;border:1px solid var(--line)}
.seg button{border-radius:999px;color:var(--ink-soft);font-weight:700}
.seg button.active{background:#37003c;color:#fff;font-weight:800;box-shadow:none}
.search{background:#fff;border-color:var(--line)}
.search input{color:var(--ink)}
.search:focus-within{background:#fff;border-color:#ff2882;box-shadow:0 0 0 3px rgba(255,40,130,.14)}
.results{background:#fff;border:1px solid var(--line);box-shadow:var(--shadow)}
.tbl .thead{color:#7a6a8c;text-transform:uppercase;letter-spacing:.10em;font-size:10px;font-weight:800;border-bottom:1px solid var(--line)}
.trow{border-bottom:1px solid #f0ecf7}
.trow:hover{background:#faf7ff}
.trow .nm,.trow .cellv{color:var(--ink)}
.badge{background:#f4effc;color:#5b2b8a}
.mcard{background:#fff;border-color:var(--line);border-radius:18px}
.mcard:hover{border-color:#d9cdea}
.mcard.open{background:#fff;border-color:#f3b6cf;box-shadow:0 18px 40px -30px rgba(55,0,60,.5)}
.mtime{color:var(--muted)}
.wdlbar{background:#eee9f6}
.tnz,.tn{background:#faf8ff;border-color:var(--line)}
.tnb{background:linear-gradient(96deg,#fdf0f6 0%,#fbf9ff 70%);border-color:#f6cfe0;color:var(--ink-soft)}
.tnb .lab{color:#c2185b}
.rteam{background:#faf8ff;border-color:var(--line)}
.bn{background:linear-gradient(180deg,#fbf9ff 0%,#fff 100%)}
.prov,.pg,.form,.bignums{background:#fbf9ff;border-color:var(--line)}
.wcell{background:#faf8ff;border-color:var(--line)}
.whdr{color:var(--muted)}
.dt{background:#fff;border:1px solid var(--line);color:var(--ink);box-shadow:var(--shadow)}
.dtk{color:#8a6fa3}
.dtt{color:var(--ink)}
.dt .dtn{color:var(--muted)}
.dtp{background:#f4effc;border-color:#e7dcfa;color:#5b2b8a}
/* the pitch itself is green, like the FPL one, inside a light card */
.pitch{background:repeating-linear-gradient(180deg,#3f9e55 0 8.4%,#3a9350 8.4% 16.8%);
  box-shadow:inset 0 0 0 1px rgba(255,255,255,.22)}
.plines{opacity:.9}
.pcard .nm{background:#fff;color:#141a33}
.dtot{background:#faf8ff;border:1px solid var(--line);color:var(--ink)}
.dtot .k{color:#8a6fa3}
.dtot .v{color:var(--ink)}
.dtot .s{color:var(--muted)}
.dt .dnote{color:var(--muted)}
.tname{display:flex;align-items:center;gap:10px}
.pav{width:32px;height:32px;border-radius:50%;object-fit:cover;object-position:top center;flex:0 0 auto;
  background:#f0ecf8;border:1px solid var(--line)}
.pavi{display:grid;place-items:center;font-size:10.5px;font-weight:800;color:#5b2b8a}
.res .pav{width:26px;height:26px}
.pagefoot{border-top:1px solid var(--line)}
@media (max-width:820px){
  .hero-inner{padding:12px 14px 22px}
  .heropix{height:104px;margin-bottom:10px}
  .heropix img{height:80px}
  .heropix img:nth-child(2),.heropix img:nth-child(4){height:92px}
  .heropix img:nth-child(3){height:104px}
  .card{border-radius:18px}
  .pav{width:22px;height:22px}
  .tname{gap:6px;min-width:0}
  .tname>span{display:block;min-width:0;overflow:hidden}
  .tname .nm{display:block;white-space:normal;overflow-wrap:anywhere;line-height:1.15}
  .tname .sub{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  /* a phone needs the player's name in full: take the width back from the number columns */
  .tbl.picks .thead,.tbl.picks .trow{grid-template-columns:20px minmax(0,1fr) 44px 38px 42px;gap:4px;padding:9px 8px}
  .tbl.picks.hasform .thead,.tbl.picks.hasform .trow{grid-template-columns:16px minmax(0,1fr) 38px 34px 40px 36px;gap:3px;padding:9px 7px}
  .tbl.picks .trow .tname{font-size:12.5px;letter-spacing:-.1px}
  .tbl.picks .trow .cellv{font-size:12.5px}
}
'''

FUTURE_CSS = r'''
/* ---------------- projected gameweeks ---------------- */
.projnote{margin:12px auto 0;max-width:800px;font-size:12.5px;line-height:1.5;color:#f2ecff;
  background:rgba(12,10,42,.36);border:1px solid rgba(255,255,255,.22);border-radius:13px;padding:11px 14px}
.projnote b{color:#fff}
@media (max-width:820px){.projnote{font-size:11.5px;padding:10px 12px;margin-top:10px;text-align:left}}
'''

FUTURE_JS = r'''
/* ---- the gameweek range: the next deadline and the projections after it ---- */
var FUTURE = (DATA.future_weeks || []).slice().sort(function(a, b){ return a.gw - b.gw; });
var FCAST = [UPCOMING].concat(FUTURE.map(function(w){ return w.gw; }));
var HISTLATEST = DATA.history.length
  ? DATA.history.map(function(h){ return h.gw; }).sort(function(a, b){ return b - a; })[0]
  : UPCOMING - 1;
var WEEKS = {};
WEEKS[UPCOMING] = {gw: UPCOMING, players: DATA.players, matches: DATA.matches, dream: M.dream,
  wave: M.wave, news: M.team_news, start: M.start, end: M.end};
FUTURE.forEach(function(w){ WEEKS[w.gw] = w; });
function isUp(){ return FCAST.indexOf(state.gw) !== -1; }
function pav(p){
  var U = M.photos && M.photos[p.i];
  if (U) return '<img class="pav" src="' + U + '" alt="" loading="lazy">';
  return '<span class="pav pavi">' + esc(initials(p.n)) + '</span>';
}
function projNoteHTML(){
  if (!isUp() || state.gw === FCAST[0]) return "";
  var w = WEEKS[state.gw] || {};
  return "<b>Projected, not published.</b> Gameweek " + state.gw + " is still ahead, and the FPL API posts that week" +
    "'" + "s team news about a day before the " + esc(w.deadline_local || "deadline") + " deadline. This runs on " +
    "results up to gameweek " + HISTLATEST + " and today" + "'" + "s official injury flags. " + (w.note || "");
}
function applyWeek(gw){
  var w = WEEKS[gw];
  if (!w) return;
  DATA.players = w.players;
  DATA.matches = w.matches;
  M.dream = w.dream;
  M.wave = w.wave;
  M.team_news = w.news || null;
  M.start = w.start;
  M.end = w.end;
  byId = {};
  DATA.players.forEach(function(p){ byId[p.i] = p; });
  RANKED = DATA.players.slice().sort(byPga);
  HAS_FORM = DATA.players.some(function(p){ return typeof p.fi === "number"; });
  teamsCache = null;
  if (!byId[state.player]) state.player = RANKED[0].i;
  if (state.fixture && !DATA.matches.some(function(m){ return m.fixture_id === state.fixture; })) state.fixture = null;
}
'''


def patch(html, stamp_txt=''):
    assert 'function newsHTML' not in html, 'template already carries the team-news patch'

    # 0. the gameweek range 17-20, done on the raw template so the inserted JS below is untouched
    def sub(old, new, n=1):
        assert html.count(old) == n, 'anchor not found (%d): %s' % (html.count(old), old[:70])
        return html.replace(old, new)

    html = sub('return {overline:"This gameweek, every fixture", left:String(DATA.matches.length)',
               'return {overline:(state.gw === FCAST[0] ? "This gameweek, every fixture" '
               ': "Gameweek " + state.gw + ", every fixture"), left:String(DATA.matches.length)')
    html = sub('var GWS = [UPCOMING].concat(DATA.history.map(function(h){ return h.gw; })',
               'var GWS = FCAST.concat(DATA.history.map(function(h){ return h.gw; })')
    html = sub("'<div class=\"tname\"><span>' + esc(p.n)",
               "'<div class=\"tname\">' + pav(p) + '<span>' + esc(p.n)", 2)
    # the name gets its own span so it can wrap to a second line on a phone
    n_name = html.count("esc(p.n) + '<span class=\"sub\">'")
    assert n_name == 2, 'name/sub anchor count %d' % n_name
    html = html.replace("esc(p.n) + '<span class=\"sub\">'",
                        "'<span class=\"nm\">' + esc(p.n) + '</span><span class=\"sub\">'")
    html = sub("'<span class=\"rn\">' + esc(p.n) + '</span>' +",
               "pav(p) + '<span class=\"rn\">' + esc(p.n) + '</span>' +")
    html = sub(r'var label = "GW " + g + (g === UPCOMING ? " \u00b7 upcoming" : " \u00b7 completed");',
               r'var label = "GW " + g + (g === UPCOMING ? " \u00b7 upcoming" '
               r': (FCAST.indexOf(g) !== -1 ? " \u00b7 projected" : " \u00b7 completed"));')
    html = sub("Compare with gameweek ' + GWS[1]", "Compare with gameweek ' + HISTLATEST")
    html = sub('state.gw = GWS[1];', 'state.gw = HISTLATEST;')
    html = sub('function render(){\n  renderHero();', 'function render(){\n  applyWeek(state.gw);\n  renderHero();')
    html = sub('  document.getElementById("kicker").textContent = kicker;',
               '  var pn = document.getElementById("projnote");\n'
               '  if (!pn){\n'
               '    var gb = document.querySelector(".gwbar");\n'
               '    if (gb && gb.parentNode){\n'
               '      pn = document.createElement("p");\n'
               '      pn.id = "projnote";\n'
               '      pn.className = "projnote";\n'
               '      gb.parentNode.insertBefore(pn, gb.nextSibling);\n'
               '    }\n'
               '  }\n'
               '  if (pn){ var pnh = projNoteHTML(); pn.innerHTML = pnh; pn.style.display = pnh ? "" : "none"; }\n'
               "  var hp = document.getElementById('heropix');\n  if (hp){\n    var D = M.dream;\n    var pool = (D && D.xi ? D.xi.slice().sort(function(a, b){ return b.ep - a.ep; }) : []).filter(function(p){ return p.img; }).slice(0, 5);\n    var order = pool.length >= 5 ? [pool[1], pool[3], pool[0], pool[2], pool[4]] : pool;\n    var sig = order.map(function(p){ return p.i; }).join(',');\n    if (hp.getAttribute('data-sig') !== sig){\n      hp.setAttribute('data-sig', sig);\n      hp.innerHTML = order.map(function(p){ return '<img src=\"' + p.img + '\" alt=\"\" title=\"' + esc(p.n) + '\">'; }).join('');\n    }\n  }\n  document.getElementById('kicker').textContent = kicker;")

    # 1. CSS
    html = html.replace('</style>', CSS + FUTURE_CSS + THEME_CSS + '</style>', 1)
    html = sub('<div class="sub">Premier League 2026/27 &middot; personal forecast model</div>',
               '<div class="wordmark">Premier League</div>'
               '<div class="sub">2026/27 &middot; personal forecast model</div>')
    html = html.replace('<div class="hero-inner">',
                        '<div class="hero-inner">\n    <div class="heropix" id="heropix" aria-hidden="true"></div>', 1)

    # 2. JS functions, inserted before the match card builder
    anchor = 'function matchCardUpcoming(m){'
    html = html.replace(anchor, JS + '\n' + anchor, 1)
    html = html.replace('var UPCOMING = M.gw;', 'var UPCOMING = M.gw;\n' + FUTURE_JS, 1)

    # 3. closed card: news block after the two team lines
    old = ("'<div class=\"mhint\"><span>Most likely <b>' + esc(m.most_likely_scoreline) + '</b></span><span><b>' + pct(m.most_likely_scoreline_probability) + '</b></span></div>' +\n"
           "    '</button>';")
    new = ("'<div class=\"mhint\"><span>Most likely <b>' + esc(m.most_likely_scoreline) + '</b></span><span><b>' + pct(m.most_likely_scoreline_probability) + '</b></span></div>' +\n"
           "    newsHTML(m, false) + '</button>';")
    assert html.count(old) == 1, 'closed card anchor not found'
    html = html.replace(old, new, 1)

    # 4. open card: news block after the detail panel
    old2 = ("'<div class=\"mteams\">' + mteamName(m.home_team) + '<div></div>' + mteamName(m.away_team, \"away\") + '</div>' +\n"
            "    detail + '</button>';") 
    assert html.count(old2) == 1, 'open card anchor not found'
    html = html.replace(old2, old2.replace("detail + '</button>';", "detail + newsHTML(m, true) + '</button>';"), 1)

    # 5. freshness banner at the top of the Matches tab, only for the upcoming gameweek
    old3 = "var card = '<section class=\"card\">' + head + note + '<div class=\"matches\">'"
    assert html.count(old3) == 1, 'renderMatch anchor not found'
    html = html.replace(old3, "var card = '<section class=\"card\">' + head + (state.gw === UPCOMING ? newsBannerHTML() : '') + note + '<div class=\"matches\">'", 1)

    # 6. the footer records the rebuild, next to the model's own generation time
    if stamp_txt:
        old_footer = ("snapshot 21 Dec 2026 11:56 EET; forecasts generated 21 Dec 2026 11:56 EET. "
                      "Built for personal use.")
        assert html.count(old_footer) == 1, 'footer anchor not found'
        html = html.replace(old_footer,
                            "model snapshot 21 Dec 2026 11:56 EET; forecasts generated 21 Dec 2026 11:56 EET; "
                            "team news and expected points refreshed " + stamp_txt + ". Built for personal use.", 1)

    # 7. the shipped card throws on a null team field (Sunderland has four of them) and the whole
    #    Team tab renders empty; make the number formatter null-safe so the tab draws
    old_f2 = "var f2 = function(v){ return v.toFixed(2); };"
    assert html.count(old_f2) == 1, 'f2 anchor not found'
    html = html.replace(old_f2, "var f2 = function(v){ return (v === null || v === undefined || isNaN(v)) ? \"\\u2013\" : v.toFixed(2); };", 1)

    # 8. tick the age and the countdown, after the markup exists and every 30 seconds
    old4 = "  writeHash();\n  wire();"
    assert html.count(old4) == 1, 'render tail anchor not found'
    html = html.replace(old4, "  writeHash();\n  tnTick();\n  wire();", 1)
    old5 = "function init(){\n  readHash();"
    assert html.count(old5) == 1, 'init anchor not found'
    html = html.replace(old5, "function init(){\n  readHash();\n  setInterval(tnTick, 30000);", 1)

    # 9. the Team tab now leads with the fixture wave, so its hero says so
    old_hero = ("    kicker = state.gw === UPCOMING ? \"Gameweek \" + UPCOMING + \" team strength\" : \"Gameweek \" + state.gw + \" goals for and against\";\n"
                "    headline = state.gw === UPCOMING\n"
                "      ? \"Ratings against a league average of 1.00, with each team's goals so far beside the model's\"")
    assert html.count(old_hero) == 1, 'team hero anchor not found'
    html = html.replace(old_hero, ("    kicker = state.gw === UPCOMING ? \"Gameweek \" + UPCOMING + \" fixtures and team strength\" : \"Gameweek \" + state.gw + \" goals for and against\";\n"
                                   "    headline = state.gw === UPCOMING\n"
                                   "      ? \"Every team's next five fixtures, then its ratings against a league average of 1.00\""), 1)

    # 10. picks table: a difficulty column for the player's next fixture
    old_h = ("? '<div class=\"thead\"><div>#</div><div>Player</div><div class=\"hide-s\">P(scores)</div>' +")
    assert html.count(old_h) == 1, 'picks header anchor not found'
    html = html.replace(old_h, old_h.replace('<div>Player</div>', '<div>Player</div><div>Next</div>'), 1)
    old_r = "        '<div class=\"cellv hide-s\" style=\"text-align:right\">' + pct(p.pg) + '</div>' +"
    assert html.count(old_r) == 1, 'picks row anchor not found'
    html = html.replace(old_r, "        '<div class=\"cellv nx\">' + nxCell(p) + '</div>' +\n" + old_r, 1)

    # 11. player card: the fixture chip carries the difficulty, and the next five fixtures sit under it
    old_c = "'<span class=\"chip popp\">vs ' + esc(p.o) + ' \\u00b7 ' + esc(p.ha) + '</span>' +"
    assert html.count(old_c) == 1, 'player chip anchor not found'
    html = html.replace(old_c, old_c + "\n    (typeof p.df === \"number\" ? '<span class=\"chip dfx ' + dcls(p.df) + '\">difficulty ' + p.df + '/5</span>' : '') +", 1)
    old_b = "  '<div class=\"bignums\">' + nums.map(function(n){"
    assert html.count(old_b) == 1, 'bignums anchor not found'
    html = html.replace(old_b, "  waveStrip(p) +\n" + old_b, 1)

    # 12. Team tab: the five-gameweek fixture wave above the team strength table
    old_t = ("  var card = '<section class=\"card\">' + head + note + '<div class=\"tbl team' + "
             "(state.gw === UPCOMING ? \"\" : \" hist\") + '\">' + thead + rowsHTML + '</div>' + foot + '</section>';\n"
             "  return state.gw === UPCOMING ? card : '<section class=\"stack\">' + weekSummaryCard(true) + card + '</section>';")
    assert html.count(old_t) == 1, 'team tab anchor not found'
    html = html.replace(old_t, old_t.replace(
        "return state.gw === UPCOMING ? card :",
        "return state.gw === UPCOMING ? waveCard() + card :"), 1)

    # 14. the dream team pitch, first thing on the Top picks tab
    old_picks = "  var card = '<section class=\"card\">' + head + filters + '<div class=\"tbl picks'"
    assert html.count(old_picks) == 1, 'picks card anchor not found'
    html = html.replace(old_picks, "  var card = dreamCard() + '<section class=\"card\">' + head + filters + '<div class=\"tbl picks'", 1)
    # the card says what the opponent is doing inside the numbers, in one line
    tilt_txt = ("Fixture effect: the goals and assists of a forward or a midfielder are scaled by about "
                "half of the opponent difficulty, clipped to 0.75-1.35 of the league average. The model "
                "backtest says that effect on attackers is real but small, so it stays modest here; clean "
                "sheets and goals conceded carry the full opponent effect.")
    html = html.replace("' + head + filters + '<div class=\"tbl picks'",
                        "' + head + '<p class=\"note tiltnote\">" + tilt_txt + "</p>' + filters + '<div class=\"tbl picks'", 1)

    # 13. say what the difficulty column is, in the picks footnote
    old_f = ("'Expected points are shown to 0.01 and cover appearance, goals, assists, clean sheet and goals conceded; "
             "bonus and the other minor scoring events are not modelled, so the figure runs about 0.16 points light per player.' +")
    assert html.count(old_f) == 1, 'picks footnote anchor not found'
    html = html.replace(old_f, old_f + (
        "\n          ' Next is the difficulty this model gives the player\\'s position in his next fixture, 1 easiest to 5 hardest; "
        "the Team tab carries the whole five-gameweek wave.' +"), 1)

    # 15. the range is 17-20 now, so every forecast test is "is this a forecast week"
    html = sub('"Gameweek " + UPCOMING + " player forecast"', '"Gameweek " + state.gw + " player forecast"')
    html = sub('"Gameweek " + UPCOMING + " fixtures"', '"Gameweek " + state.gw + " fixtures"')
    html = sub('"Gameweek " + UPCOMING + " fixtures and team strength"',
               '"Gameweek " + state.gw + " fixtures and team strength"')
    html = sub('"Gameweek " + UPCOMING + " top picks"', '"Gameweek " + state.gw + " top picks"')
    html = html.replace('state.gw === UPCOMING', 'isUp()').replace('state.gw !== UPCOMING', '!isUp()')
    return html



# ------------------------------------------------------------------ ask tab
# The fifth tab answers questions from the payload with fixed rules, and the player card can put
# two players side by side.  It is a pure reader: it changes no number, and it is applied to the
# finished page so a rebuild cannot lose it.
ASK_CSS = r"""
/* ---------------- ask tab ---------------- */
/* five tabs now share the strip: keep them on one line on a phone */
@media (max-width:820px){
  .tabs{gap:4px;padding:3px}
  .tab{font-size:12.5px;padding:8px 4px;letter-spacing:0}
}
@media (max-width:380px){
  .tabs{gap:3px}
  .tab{font-size:11.5px;padding:7px 3px}
}

.askhead{align-items:center}
.askid{display:flex;align-items:center;gap:11px;min-width:0}
.askav{width:46px;height:46px;border-radius:50%;object-fit:cover;object-position:50% 18%;flex:0 0 auto;
  border:2px solid #fff;box-shadow:0 9px 18px -12px rgba(21,16,48,.95);background:#eceef5}
.asknm{font-size:18px;font-weight:800;letter-spacing:-.01em;color:var(--ink);line-height:1.15}
.asksub{font-size:11.5px;font-weight:700;color:var(--muted);margin-top:2px}
.askcredit{margin-top:8px;padding-top:7px;border-top:1px dotted var(--line);font-size:10.5px;color:var(--muted)}
@media (max-width:820px){
  .askav{width:40px;height:40px}
  .asknm{font-size:16.5px}
}
.askrow{display:flex;gap:8px;align-items:stretch;margin-top:2px}
.askin{
  flex:1;min-width:0;display:flex;align-items:center;gap:9px;
  padding:0 12px;background:var(--field);border:1.5px solid var(--line);border-radius:14px;
  transition:border-color .15s ease,box-shadow .15s ease;
}
.askin:focus-within{border-color:#b9a6f0;box-shadow:0 0 0 3px rgba(122,80,240,.13);background:#fff}
.askin svg{width:17px;height:17px;flex:0 0 auto;color:var(--muted)}
.askin input{
  flex:1;min-width:0;border:0;background:none;outline:none;padding:12px 0;
  font-size:14.5px;font-family:inherit;color:var(--ink);
}
.askin input::placeholder{color:#9aa1b4;font-weight:500}
.askgo{
  flex:0 0 auto;border:0;border-radius:14px;padding:0 18px;cursor:pointer;
  background:linear-gradient(118deg,var(--c1) 0%,var(--c2) 46%,var(--c3) 100%);
  color:#fff;font-size:13.5px;font-weight:800;letter-spacing:.01em;font-family:inherit;
}
.askgo:hover{filter:brightness(1.06)}
.askgo:focus-visible{outline:2px solid var(--c2);outline-offset:2px}

.askchips{display:flex;flex-wrap:wrap;gap:7px;margin-top:12px}
.askchip{
  border:1px solid var(--line);background:var(--field);color:var(--ink-soft);
  border-radius:999px;padding:7px 13px;font-size:12.5px;font-weight:700;
  cursor:pointer;font-family:inherit;line-height:1.35;
}
.askchip:hover{background:#f2ecfe;border-color:#e6d9fd;color:#5a24c9}
.askchip:focus-visible{outline:2px solid var(--c2);outline-offset:2px}

.asksel{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 10px;margin-top:12px}
.asksel .fk{display:grid;gap:4px;min-width:0}
.asksel label{font-size:9.5px;font-weight:800;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
.asksel select{
  width:100%;min-width:0;border:1.5px solid var(--line);border-radius:11px;background:#fff;
  padding:8px 9px;font-size:12.5px;font-weight:700;color:var(--ink);font-family:inherit;
  appearance:none;-webkit-appearance:none;text-overflow:ellipsis;
}
.asksel select:focus-visible{outline:2px solid var(--c2);outline-offset:1px}

.ans{margin-top:16px;padding-top:15px;border-top:1px dashed var(--line)}
.ansh{font-size:15px;font-weight:800;line-height:1.65;color:var(--ink)}
.ansh b{color:#5a24c9;font-weight:900;font-variant-numeric:tabular-nums}
.ansp{margin-top:7px;font-size:13px;line-height:1.75;color:var(--ink-soft)}
.ansp b{color:var(--ink);font-weight:800;font-variant-numeric:tabular-nums}
.ansp .atsub{color:var(--muted);font-weight:700;font-size:11.5px}
.ansq{margin-top:6px;font-size:11.5px;font-weight:700;color:var(--muted)}

.atbl{margin-top:12px;--cols:minmax(0,1.5fr) 46px 58px 52px 56px}
.atbl.t-cap{--cols:minmax(0,1.5fr) 46px 58px 52px 56px}
.atbl.t-pos{--cols:minmax(0,1.6fr) 58px 52px 56px 58px}
.atbl.t-alt{--cols:minmax(0,1.35fr) 54px 56px 58px 50px 52px}
.atbl.t-team{--cols:minmax(0,1.1fr) 66px 50px 54px minmax(0,1.6fr)}
.atbl.t-inj{--cols:minmax(0,1.1fr) 74px 54px minmax(0,1.7fr)}
.atbl.t-value{--cols:minmax(0,1.6fr) 54px 52px 58px 50px}
.atbl.t-best{--cols:minmax(0,1.6fr) 58px 52px 56px 58px}
.atbl.t-hist{--cols:70px 50px 62px 46px 50px 46px 62px}
.atbl.t-hist2{--cols:70px 66px 46px 50px 62px 60px}
.atbl.t-hist3{--cols:64px minmax(0,1fr) 58px minmax(0,1fr) 58px}
.askwave{margin-top:12px;padding-top:10px;border-top:1px solid #f1f3f8}
/* the run reads left to right, like the wave on the Team tab */
.askwave .wstrip{direction:ltr}
.askwave:first-of-type{border-top:0;padding-top:0}
.askwavet{display:flex;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:6px}
.askwavet b{font-size:13px;font-weight:800;color:var(--ink)}
.askmean{font-size:12px;font-weight:900;color:#5a24c9;font-variant-numeric:tabular-nums}
.atbl .ath,.atbl .atr{display:grid;grid-template-columns:var(--cols);gap:7px;align-items:center}
.atbl .ath{
  font-size:9.5px;font-weight:800;letter-spacing:.08em;color:var(--muted);
  padding-bottom:5px;border-bottom:1px solid var(--line);
}
.atbl .ath span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.atbl .atr{padding:6px 0;border-bottom:1px solid #f1f3f8;font-size:12.5px;color:var(--ink-soft)}
.atbl .atr:last-child{border-bottom:0}
.atbl .atr b{color:var(--ink);font-weight:800}
.atbl .atr > span{text-align:left}
.atbl .atr .n{font-variant-numeric:tabular-nums;font-weight:700}
.atbl .atr .w{color:var(--muted);font-size:11px}
.atbl .atr .hi{color:#5a24c9;font-weight:900;font-variant-numeric:tabular-nums}
.atbl .atr .ok{color:var(--good);font-weight:800}
.atbl .atr .no{color:var(--bad);font-weight:800}
.anssrc{
  margin-top:11px;font-size:11px;line-height:1.7;color:var(--muted);
  border-top:1px dotted var(--line);padding-top:8px;
}
.anssrc b{color:var(--ink-soft)}
.ansno{
  margin-top:14px;padding:13px 15px;border-radius:13px;
  background:#fff8e8;border:1px solid #f2e0b4;font-size:13px;line-height:1.75;color:#6b4a00;
}
.ansno b{color:#4a3200}

/* the aside that explains the rules */
.askhow ul{margin:8px 0 0;padding:0;list-style:none;display:grid;gap:9px}
.askhow li{font-size:12.5px;line-height:1.7;color:var(--ink-soft);padding-left:18px;position:relative}
.askhow li::before{
  content:"";position:absolute;left:0;top:7px;width:7px;height:7px;border-radius:50%;
  background:linear-gradient(120deg,var(--c1),var(--c3));
}
.askhow li b{color:var(--ink);font-weight:800}
.asklegend{margin-top:14px;padding:11px 13px;border-radius:12px;background:var(--field);
  border:1px solid var(--line);font-size:11.5px;line-height:1.8;color:var(--muted)}
.asklegend b{color:var(--ink-soft);font-weight:800;font-variant-numeric:tabular-nums}

/* ---------------- AI mode ---------------- */
.aimode{display:inline-flex;gap:3px;padding:3px;border:1px solid var(--line);border-radius:11px;background:var(--field);margin:0 0 12px}
.aimode button{border:0;background:none;border-radius:8px;padding:6px 16px;font-size:12.5px;font-weight:800;color:var(--muted);cursor:pointer;font-family:inherit}
.aimode button.on{background:#fff;color:var(--ink);box-shadow:0 3px 9px -6px rgba(21,16,48,.8)}
.aimode button:focus-visible{outline:2px solid var(--c2);outline-offset:1px}

.aikeybox{border:1px solid #e6d9fd;background:linear-gradient(96deg,#f8f4ff 0%,#fdfdff 70%);border-radius:14px;padding:14px 15px}
.aikeyhead{font-size:13.5px;font-weight:800;color:var(--ink)}
.aikeynote{margin:6px 0 10px;font-size:11.5px;line-height:1.65;color:var(--muted)}
.aikeyrow{display:flex;gap:8px}
.aikeyrow input{flex:1;min-width:0;border:1.5px solid var(--line);border-radius:11px;background:#fff;padding:9px 11px;font-size:13px;font-family:inherit;color:var(--ink)}
.aikeyrow input:focus-visible{outline:2px solid var(--c2);outline-offset:1px}
.aikeybtn{border:0;border-radius:11px;padding:0 16px;background:#5a24c9;color:#fff;font-size:12.5px;font-weight:800;cursor:pointer;font-family:inherit}
.aikeybtn:hover{background:#4a1cab}
.aikeyfoot{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}
.aimodel{border:1px solid var(--line);background:#fff;border-radius:999px;padding:5px 12px;font-size:11.5px;font-weight:700;color:var(--muted);cursor:pointer;font-family:inherit}
.aimodel.on{background:#f2ecfe;border-color:#e6d9fd;color:#5a24c9}

.aibar{display:flex;align-items:center;gap:9px;flex-wrap:wrap;font-size:11.5px;color:var(--muted);margin-bottom:10px}
.aion{font-weight:800;color:#5a24c9;background:#f2ecfe;border:1px solid #e6d9fd;border-radius:999px;padding:4px 10px}
.aikeyok{font-variant-numeric:tabular-nums}
.aiclear{margin-left:auto;border:1px solid var(--line);background:#fff;border-radius:9px;padding:4px 10px;font-size:11px;font-weight:700;color:var(--muted);cursor:pointer;font-family:inherit}
.aiclear:hover{color:var(--bad);border-color:#f8d3da;background:#fdecef}
.aiwait{font-size:13px;color:var(--muted);padding:10px 0}
.aians{margin-top:4px;padding:14px 15px;border-radius:14px;background:#fbf8ff;border:1px solid #e6d9fd}
.aibadge{display:inline-block;font-size:9.5px;font-weight:800;letter-spacing:.09em;text-transform:uppercase;color:#5a24c9;background:#f2ecfe;border:1px solid #e6d9fd;border-radius:999px;padding:3px 9px;margin-bottom:9px}
.aitext{font-size:13.5px;line-height:1.75;color:var(--ink-soft)}
.aisent{margin-top:10px;padding-top:8px;border-top:1px dotted #e6d9fd;font-size:10.5px;color:var(--muted)}

/* ---------------- player comparison ---------------- */
.cmpbtn{
  margin-left:auto;flex:0 0 auto;border:1px solid #dccdfb;background:#f7f2ff;color:#5a24c9;
  border-radius:999px;padding:5px 13px;font-size:12px;font-weight:800;cursor:pointer;
  font-family:inherit;line-height:1.35;
}
.cmpbtn:hover{background:#efe6ff}
.cmpbtn.on{background:#5a24c9;border-color:#5a24c9;color:#fff}
.cmpbtn:focus-visible{outline:2px solid var(--c2);outline-offset:2px}

.cmpbar{display:flex;align-items:center;gap:8px;margin-top:12px}
.cmpbar label{font-size:11.5px;font-weight:800;color:var(--muted);flex:0 0 auto}
.cmpbar select{
  flex:1;min-width:0;border:1.5px solid var(--line);border-radius:11px;background:#fff;
  padding:9px 10px;font-size:13px;font-weight:700;color:var(--ink);font-family:inherit;
  appearance:none;-webkit-appearance:none;
}
.cmpbar select:focus-visible{outline:2px solid var(--c2);outline-offset:1px}
.cmpx{
  flex:0 0 auto;width:32px;height:32px;border-radius:10px;border:1px solid var(--line);
  background:var(--field);color:var(--muted);font-size:17px;font-weight:800;cursor:pointer;
  font-family:inherit;line-height:1;
}
.cmpx:hover{background:#fdecef;border-color:#f8d3da;color:var(--bad)}

.cmptbl{margin-top:14px;--cols:minmax(64px,.95fr) minmax(0,1.15fr) minmax(0,1.15fr) 62px}
.cmptbl .ch,.cmptbl .cr{display:grid;grid-template-columns:var(--cols);gap:7px;align-items:center}
.cmptbl .ch{padding-bottom:7px;border-bottom:1px solid var(--line)}
.cmptbl .ch .k{font-size:9.5px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.cmptbl .ch .p{font-size:12.5px;font-weight:800;color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cmptbl .ch .p span{display:block;font-size:10.5px;font-weight:700;color:var(--muted)}
.cmptbl .cr{padding:7px 0;border-bottom:1px solid #f1f3f8;font-size:13px;color:var(--ink-soft)}
.cmptbl .cr:last-child{border-bottom:0}
.cmptbl .cr .k{font-size:11.5px;font-weight:800;color:var(--muted)}
.cmptbl .cr .v{font-variant-numeric:tabular-nums;font-weight:800;color:var(--ink)}
.cmptbl .cr .d{font-variant-numeric:tabular-nums;font-size:12px;font-weight:800;text-align:right;direction:ltr}
.cmptbl .cr .d.good{color:var(--good)}
.cmptbl .cr .d.bad{color:var(--bad)}
.cmptbl .cr .d.flat{color:var(--muted)}
.cmpnote{margin-top:10px;font-size:11.5px;line-height:1.7;color:var(--muted)}

@media (max-width:820px){
  .asksel{gap:8px}
  .askgo{padding:0 14px;font-size:12.5px}
  .askin input{font-size:13.5px;padding:11px 0}
  .atbl{--cols:minmax(0,1.25fr) 40px 52px 46px 50px}
  .atbl.t-cap{--cols:minmax(0,1.2fr) 38px 46px 42px 46px}
  .atbl.t-pos{--cols:minmax(0,1.2fr) 46px 42px 44px 46px}
  .atbl.t-alt{--cols:minmax(0,1.1fr) 44px 46px 44px 38px 42px}
  .atbl.t-team{--cols:minmax(0,1fr) 50px 40px 42px minmax(0,1.15fr)}
  .atbl.t-inj{--cols:minmax(0,1fr) 54px 42px minmax(0,1.25fr)}
  .atbl.t-value{--cols:minmax(0,1.15fr) 42px 42px 46px 38px}
  .atbl.t-best{--cols:minmax(0,1.2fr) 46px 42px 44px 46px}
  .atbl.t-hist{--cols:52px 38px 44px 34px 38px 34px 46px}
  .atbl.t-hist2{--cols:52px 46px 34px 38px 46px 44px}
  .atbl.t-hist3{--cols:48px minmax(0,1fr) 40px minmax(0,1fr) 40px}
  .atbl.t-hist .ath,.atbl.t-hist2 .ath,.atbl.t-hist3 .ath{font-size:8.5px;letter-spacing:0}
  .atbl .atr,.atbl .ath{font-size:11.5px;gap:5px}
  .askwave{margin-top:10px}
  .askwavet b{font-size:12px}
  .cmptbl{--cols:minmax(58px,.9fr) minmax(0,1.1fr) minmax(0,1.1fr) 56px}
  .cmptbl .cr{font-size:12px}
  .cmptbl .ch .p{font-size:11.5px}
  .cmpbtn{padding:5px 11px;font-size:11.5px}
}

"""

ASK_JS = r"""
/* ---------------- ask tab: deterministic answers read from the payload ---------------- */
/* Every figure below is a field of the card's own payload. Where a number is arithmetic on two
   payload fields (a price saving, points per million) both inputs are printed in the same row.
   Nothing here calls the network and nothing estimates: an unknown question is refused. */
var ASK_FIELDS = '<b>ep</b> expected points · <b>em</b> expected minutes · <b>p60</b> P(plays 60+) · ' +
  '<b>pga</b> P(goal or assist) · <b>pr</b> price · <b>df</b> fixture difficulty · <b>fi</b> form · ' +
  '<b>dd</b> wave difficulty · <b>xp11</b> / <b>xp_cap</b> the card XI';

function arNorm(s){
  return String(s || "").toLowerCase()
    .replace(/[\u064B-\u0652\u0670\u0640]/g, "")
    .replace(/[\u0623\u0625\u0622\u0671]/g, "\u0627")
    .replace(/\u0649/g, "\u064A")
    .replace(/\u0629/g, "\u0647")
    .replace(/[\u0660-\u0669]/g, function(d){ return String("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669".indexOf(d)); })
    .replace(/[\u06F0-\u06F9]/g, function(d){ return String("\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9".indexOf(d)); })
    .replace(/\s+/g, " ").trim();
}

function askList(){
  return (DATA.players || []).filter(function(p){ return p && byId[p.i]; });
}
function askByEp(list){
  return list.slice().sort(function(a, b){
    if (b.ep !== a.ep) return b.ep - a.ep;
    return a.n.localeCompare(b.n);
  });
}
function aSub(p){ return '<span class="atsub">' + esc(p.t) + ' \u00b7 ' + esc(p.p) + '</span>'; }
function aPlayers(n){ return n === 1 ? '1 player' : (n + ' players'); }
function aTbl(cls, head, rows){
  var h = '<div class="atbl ' + cls + '"><div class="ath">' +
    head.map(function(x){ return '<span>' + esc(x) + '</span>'; }).join('') + '</div>';
  rows.forEach(function(r){
    h += '<div class="atr">' + r.map(function(c){ return '<span>' + c + '</span>'; }).join('') + '</div>';
  });
  return h + '</div>';
}
function aSrc(txt){ return '<div class="anssrc">' + txt + '</div>'; }
function aNo(msg){
  return '<div class="ansno"><b>I don\'t know.</b> ' +
    (msg || 'That is not one of the questions this tab answers, and I will not guess a number that is not in the data.') +
    '<br>It answers: who the captain is · the best 3 in a position · a cheaper alternative · team news · ' +
    'injuries in a fixture · the hardest fixture run · the best value for the price · last season’s points · ' +
    'minutes by season · whether he is a regular starter · two histories side by side.</div>';
}
function aIntro(){
  return '<div class="ansp">Type a question or tap one of the buttons above. Answers are read from the ' +
    'numbers on this card for the gameweek selected; when the data does not hold the answer it says ' +
    '<b>I don\'t know</b> instead of guessing.</div>';
}
function aPrice(v){ return '\u00a3' + Number(v).toFixed(1) + 'm'; }
function aChance(ch){ return (ch === null || ch === undefined) ? '\u2013' : (ch + '%'); }

/* ---- 1. the captain ---- */
function askCaptain(){
  var list = askList();
  if (!list.length) return aNo('There are no players in this gameweek\'s data.');
  var top = askByEp(list).slice(0, 5);
  var D = M.dream, cap = null, intro;
  if (D && D.gw === dataGw && D.cap && byId[D.cap] && typeof byId[D.cap].ep === 'number'){
    cap = byId[D.cap];
    intro = 'The card\'s captain for <b>GW' + dataGw + '</b> is <b>' + esc(cap.n) + '</b> ' + aSub(cap) +
      ' at <b>' + p2(cap.ep) + '</b> expected points. The eleven totals <b>' + p2(D.xp11) +
      '</b>; with the armband, <b>' + p2(D.xp_cap) + '</b>.';
  } else {
    cap = top[0];
    intro = 'The card\'s XI is built for another gameweek, so there is no captain here. The highest ' +
      'expected points in <b>GW' + dataGw + '</b> is <b>' + esc(cap.n) + '</b> ' + aSub(cap) + ' at <b>' +
      p2(cap.ep) + '</b>.';
  }
  var rows = top.map(function(p){
    return [
      '<b>' + esc(p.n) + '</b> ' + (p.i === cap.i ? '<span class="atsub">captain</span>' : '<span class="atsub">' + esc(p.t) + '</span>'),
      esc(p.p), '<span class="hi">' + p2(p.ep) + '</span>', f1(p.em), pctTxt(p.p60)
    ];
  });
  return '<div class="ansh">' + intro + '</div>' +
    aTbl('t-cap', ['Player', 'Pos', 'xPts', 'Mins', 'P(60+)'], rows) +
    '<div class="ansp">Those five are the week\'s five highest expected points, not five captains.</div>' +
    aSrc('Read from this gameweek\'s data: <b>ep</b>, <b>em</b> and <b>p60</b> per player, plus ' +
      '<b>xp11</b> and <b>xp_cap</b> from the card XI. Nothing is computed outside the card.');
}

/* ---- 2. the best three in a position ---- */
function askPos(pos){
  var lab = {GKP:'goalkeepers', DEF:'defenders', MID:'midfielders', FWD:'forwards'}[pos] || pos;
  var list = askList().filter(function(p){ return p.p === pos; });
  if (!list.length) return aNo('There are no players in position ' + esc(pos) + ' in this gameweek\'s data.');
  var sorted = askByEp(list), top = sorted.slice(0, 3);
  var rows = top.map(function(p, i){
    return [
      '<span class="w">' + (i + 1) + '</span> <b>' + esc(p.n) + '</b> <span class="atsub">' + esc(p.t) + '</span>',
      '<span class="hi">' + p2(p.ep) + '</span>', f1(p.em), pctTxt(p.p60), aPrice(p.pr)
    ];
  });
  var rest = sorted[3]
    ? 'Next is <b>' + esc(sorted[3].n) + '</b> at <b>' + p2(sorted[3].ep) + '</b> expected points.'
    : 'There is no fourth player in this position.';
  return '<div class="ansh">Top 3 ' + lab + ' in <b>GW' + dataGw + '</b> by expected points \u2014 ' +
    aPlayers(list.length) + ' in the position.</div>' +
    aTbl('t-pos', ['Player', 'xPts', 'Mins', 'P(60+)', 'Price'], rows) +
    '<div class="ansp">' + rest + '</div>' +
    aSrc('Read from this gameweek\'s data: <b>ep</b> for every player in the position, with <b>em</b>, ' +
      '<b>p60</b> and <b>pr</b>. Ordered by <b>ep</b>, ties broken by name.');
}

/* ---- 3. a cheaper alternative to a player ---- */
function askAlt(pid){
  var t = byId[pid];
  if (!t) return aNo('That player is not in the selected gameweek\'s data.');
  var cands = askList().filter(function(p){ return p.p === t.p && p.pr < t.pr; });
  if (!cands.length){
    return aNo('There is no cheaper player than <b>' + esc(t.n) + '</b> (' + aPrice(t.pr) + ' \u00b7 ' + esc(t.p) +
      ') in the card.');
  }
  var top = askByEp(cands).slice(0, 3);
  var rows = top.map(function(p){
    return [
      '<b>' + esc(p.n) + '</b> <span class="atsub">' + esc(p.t) + '</span>',
      aPrice(p.pr), '\u2212' + (t.pr - p.pr).toFixed(1) + 'm',
      '<span class="hi">' + p2(p.ep) + '</span>', f1(p.em), pctTxt(p.p60)
    ];
  });
  return '<div class="ansh">Cheaper alternatives to <b>' + esc(t.n) + '</b> ' + aSub(t) + ' at ' + aPrice(t.pr) + '.</div>' +
    '<div class="ansp">The rule: same position, lower price, ordered by expected points rather than by price, ' +
      'so the pick is not someone who never gets on the pitch.</div>' +
    aTbl('t-alt', ['Player', 'Price', 'Cheaper by', 'xPts', 'Mins', 'P(60+)'], rows) +
    aSrc('Read from this gameweek\'s data: <b>pr</b>, <b>ep</b>, <b>em</b> and <b>p60</b>. "Cheaper by" is the ' +
      'player\'s price minus the alternative\'s; the two columns beside it are the numbers it came from.');
}

/* ---- 4. a team's news ---- */
function askTeam(team){
  var N = M.team_news;
  if (!team) return aNo('Pick a team from the list first.');
  if (!N || !N.teams) return aNo('Team news is not in this gameweek\'s data.');
  var rows = (N.teams[team] || []);
  if (!rows.length) return aNo('No player at <b>' + esc(team) + '</b> carries a flag in the card.');
  var out = rows.filter(function(r){ return r.st !== 'd'; });
  var dbt = rows.filter(function(r){ return r.st === 'd'; });
  var body = rows.slice(0, 12).map(function(r){
    return [
      '<b>' + esc(r.n) + '</b> <span class="atsub">' + esc(r.p) + '</span>',
      '<span class="' + (r.st === 'd' ? 'w' : 'no') + '">' + esc(r.lab) + '</span>',
      aChance(r.ch), aPrice(r.price),
      '<span class="w">' + esc(r.note || '\u2013') + '</span>'
    ];
  });
  return '<div class="ansh"><b>' + esc(team) + '</b>: ' + aPlayers(rows.length) + ' flagged \u2014 ' +
    aPlayers(out.length) + ' out of the squad, ' +
    (dbt.length ? aPlayers(dbt.length) + ' doubtful' : 'none doubtful') + '.</div>' +
    aTbl('t-team', ['Player', 'Status', 'Chance', 'Price', 'Note'], body) +
    (rows.length > 12 ? '<div class="ansp">Showing the first 12 of ' + rows.length + ' in the card.</div>' : '') +
    aSrc('These are the FPL API flags themselves: <b>st</b> status, <b>ch</b> chance of playing, <b>note</b> ' +
      'the note, <b>price</b> the price. Last pulled <b>' + esc(N.pulled_local || '\u2013') + '</b>. No cause is ' +
      'inferred from me.');
}

/* ---- 5. who is injured in a fixture ---- */
function askMatchInj(fx){
  var m = null;
  (DATA.matches || []).forEach(function(x){ if (x && x.fixture_id === fx) m = x; });
  if (!m) return aNo('Pick a fixture from the list first; fixtures are available in the forecast gameweeks.');
  var N = M.team_news;
  if (!N || !N.teams) return aNo('Team news is not in this gameweek\'s data.');
  var sides = [m.home_team, m.away_team];
  var inj = [], dbt = 0;
  sides.forEach(function(t){
    (N.teams[t] || []).forEach(function(r){
      if (r.st === 'i') inj.push({t: t, r: r});
      else if (r.st === 'd') dbt++;
    });
  });
  var title = '<b>' + esc(sides[0]) + '</b> v <b>' + esc(sides[1]) + '</b>';
  if (!inj.length){
    return aNo('No player is flagged injured in ' + title + (dbt ? ', though ' + aPlayers(dbt) + ' doubtful.' : '.'));
  }
  var rows = inj.map(function(x){
    return [
      '<b>' + esc(x.r.n) + '</b> <span class="atsub">' + esc(x.r.p) + '</span>',
      '<span class="atsub">' + esc(x.t) + '</span>', aPrice(x.r.price),
      '<span class="w">' + esc(x.r.note || '\u2013') + '</span>'
    ];
  });
  return '<div class="ansh">Injuries in ' + title + ' \u2014 ' + esc(kickDate(m.kickoff_utc)) + '.</div>' +
    '<div class="ansp">' + aPlayers(inj.length) + ' carry an injury flag' +
      (dbt ? ', plus ' + aPlayers(dbt) + ' doubtful not listed here.' : '.') + '</div>' +
    aTbl('t-inj', ['Player', 'Team', 'Price', 'Note'], rows) +
    aSrc('Read from the FPL API flags (<b>st = i</b> is injured, <b>note</b> the note, <b>price</b> the price) ' +
      'and this gameweek\'s fixture list. Last pulled <b>' + esc(N.pulled_local || '\u2013') + '</b>.');
}

/* ---- 6. the hardest fixture run ---- */
function askWave(){
  var W = M.wave;
  if (!W || !W.teams) return aNo('The fixture wave is not in this gameweek\'s data.');
  var teams = Object.keys(W.teams);
  if (!teams.length) return aNo('The fixture wave is empty in this gameweek\'s data.');
  var mean = function(t){
    var rows = W.teams[t];
    return rows.reduce(function(a, x){ return a + x.dd; }, 0) / rows.length;
  };
  var sorted = teams.slice().sort(function(a, b){ return mean(b) - mean(a) || a.localeCompare(b); });
  var top = sorted.slice(0, 3), soft = sorted[sorted.length - 1];
  var gws = W.gws;
  var rows = top.map(function(t){
    var cells = W.teams[t].map(function(x){
      return '<div class="wcell"><div class="wtop"><span class="wgw">GW' + x.gw + '</span>' + dchip(x.dd) + '</div>' +
        '<div class="wopp">' + esc(tcode(x.opp)) + ' <span class="wha">' + (x.ha === 'home' ? 'H' : 'A') + '</span></div></div>';
    }).join('');
    return '<div class="askwave"><div class="askwavet"><b>' + esc(t) + '</b>' +
      '<span class="askmean">' + mean(t).toFixed(2) + '</span></div>' +
      '<div class="wstrip">' + cells + '</div></div>';
  }).join('');
  return '<div class="ansh">Hardest run over the next ' + gws.length + ' gameweeks (GW' + gws[0] + '\u2013GW' +
    gws[gws.length - 1] + '): <b>' + esc(top[0]) + '</b> at an average difficulty of <b>' + mean(top[0]).toFixed(2) +
    '</b>.</div>' +
    '<div class="ansp">Each number is the card\'s difficulty for that opponent: 1 is the easiest tenth of the ' +
      'season\'s fixtures and 5 the hardest. Easiest run in the same window: <b>' + esc(soft) + '</b> at <b>' +
      mean(soft).toFixed(2) + '</b>.</div>' +
    rows +
    aSrc('Those are <b>dd</b>, <b>opp</b> and <b>ha</b> for each team in <b>wave</b>; the average is the five ' +
      'cells added up and divided by 5. No difficulty is computed outside the card.');
}

/* ---- 7. the best value for the price ---- */
function askValue(){
  var list = askList().filter(function(p){ return p.pr > 0 && p.em >= 30; });
  if (!list.length) return aNo('No player in this gameweek\'s data is expected to play 30 minutes.');
  var sorted = list.slice().sort(function(a, b){
    var va = a.ep / a.pr, vb = b.ep / b.pr;
    if (vb !== va) return vb - va;
    return a.n.localeCompare(b.n);
  });
  var top = sorted.slice(0, 5);
  var rows = top.map(function(p){
    return [
      '<b>' + esc(p.n) + '</b> <span class="atsub">' + esc(p.t) + ' \u00b7 ' + esc(p.p) + '</span>',
      aPrice(p.pr), '<span class="n">' + p2(p.ep) + '</span>',
      '<span class="hi">' + (p.ep / p.pr).toFixed(2) + '</span>', f1(p.em)
    ];
  });
  return '<div class="ansh">Most expected points per million in <b>GW' + dataGw + '</b>, for players expected ' +
    'to play at least <b>30 minutes</b> (' + aPlayers(list.length) + ').</div>' +
    aTbl('t-value', ['Player', 'Price', 'xPts', 'xPts/\u00a3m', 'Mins'], rows) +
    aSrc('<b>xPts/\u00a3m</b> is <b>ep</b> divided by <b>pr</b>, the two columns beside it. The 30-minute ' +
      'floor is <b>em</b>, there so the list is not full of players who do not get on.');
}

/* ---- the best player overall ---- */
function askBest(){
  var list = askList();
  if (!list.length) return aNo('There are no players in this gameweek\'s data.');
  var top = askByEp(list).slice(0, 5);
  var rows = top.map(function(p, i){
    return [
      '<span class="w">' + (i + 1) + '</span> <b>' + esc(p.n) + '</b> <span class="atsub">' + esc(p.t) + ' \u00b7 ' + esc(p.p) + '</span>',
      '<span class="hi">' + p2(p.ep) + '</span>', f1(p.em), pctTxt(p.p60), aPrice(p.pr)
    ];
  });
  return '<div class="ansh">The five highest expected points in <b>GW' + dataGw + '</b>.</div>' +
    aTbl('t-best', ['Player', 'xPts', 'Mins', 'P(60+)', 'Price'], rows) +
    aSrc('Read from this gameweek\'s data: <b>ep</b>, <b>em</b>, <b>p60</b> and <b>pr</b>.');
}

/* ---- completed seasons, read from the card's history_past ---- */
/* Each row is [season start year, points, minutes, goals, assists, starts, start cost, end cost],
   straight from the FPL element summary. A player with no rows has no history in the card: the
   answers below say so rather than treating him as a zero. */
function histFor(p){
  var H = DATA.history_past;
  if (!H || !p) return [];
  var rows = H[String(p.i)] || H[p.i] || [];
  return rows.slice().sort(function(a, b){ return a[0] - b[0]; });
}
function seasonLabel(sy){
  var b = (sy + 1) % 100;
  return sy + '/' + (b < 10 ? '0' + b : b);
}
function histName(p){ return '<b>' + esc(p.n) + '</b> ' + aSub(p); }
function aNoHist(p){
  return aNo('The card carries <b>no completed-season history</b> for ' + histName(p) +
    '. I will not read that as zero points or zero minutes.');
}

/* ---- last season's points ---- */
function askLastSeason(pid){
  var p = byId[pid];
  if (!p) return aNo('That player is not in the selected gameweek\'s data.');
  var rows = histFor(p);
  if (!rows.length) return aNoHist(p);
  var r = rows[rows.length - 1];
  var intro = histName(p) + ' scored <b>' + r[1] + '</b> points in <b>' + seasonLabel(r[0]) + '</b>, ' +
    'his most recent completed season in the card: <b>' + r[2].toLocaleString('en-GB') + '</b> minutes, ' +
    '<b>' + r[5] + '</b> starts, <b>' + r[3] + '</b> goals and <b>' + r[4] + '</b> assists. ' +
    'He began that season at <b>' + aPrice(r[6] / 10) + '</b> and finished it at <b>' + aPrice(r[7] / 10) + '</b>.';
  var recent = rows.slice(-5).reverse();
  var body = recent.map(function(x){
    return [
      '<b>' + seasonLabel(x[0]) + '</b>',
      '<span class="hi">' + x[1] + '</span>',
      x[2].toLocaleString('en-GB'),
      x[3], x[4], x[5], aPrice(x[6] / 10)
    ];
  });
  return '<div class="ansh">' + intro + '</div>' +
    aTbl('t-hist', ['Season', 'Points', 'Minutes', 'Goals', 'Assists', 'Starts', 'Start price'], body) +
    '<div class="ansp">Most recent ' + (recent.length < rows.length ? recent.length + ' of ' + rows.length : rows.length) +
      ' completed ' + (rows.length === 1 ? 'season' : 'seasons') + ' in the card.</div>' +
    aSrc('Read from <b>history_past</b> for this player: <b>season_name</b>, <b>total_points</b>, ' +
      '<b>minutes</b>, <b>goals_scored</b>, <b>assists</b>, <b>starts</b>, <b>start_cost</b>.');
}

/* ---- minutes by season ---- */
function askMinutes(pid){
  var p = byId[pid];
  if (!p) return aNo('That player is not in the selected gameweek\'s data.');
  var rows = histFor(p);
  if (!rows.length) return aNoHist(p);
  var totalMin = rows.reduce(function(a, x){ return a + x[2]; }, 0);
  var totalPts = rows.reduce(function(a, x){ return a + x[1]; }, 0);
  var shown = rows.slice().reverse();
  var body = shown.map(function(x){
    return [
      '<b>' + seasonLabel(x[0]) + '</b>',
      '<span class="hi">' + x[2].toLocaleString('en-GB') + '</span>',
      x[5], x[1], aPrice(x[6] / 10), aPrice(x[7] / 10)
    ];
  });
  return '<div class="ansh">' + histName(p) + ' has <b>' + rows.length + '</b> completed ' +
    (rows.length === 1 ? 'season' : 'seasons') + ' in the card, <b>' + totalMin.toLocaleString('en-GB') +
    '</b> minutes and <b>' + totalPts + '</b> points across them.</div>' +
    aTbl('t-hist2', ['Season', 'Minutes', 'Starts', 'Points', 'Start price', 'End price'], body) +
    aSrc('Read from <b>history_past</b>: <b>minutes</b>, <b>starts</b>, <b>total_points</b>, ' +
      '<b>start_cost</b>, <b>end_cost</b> for each season. The totals are those minutes and points added up.');
}

/* ---- is he a regular starter ---- */
function askStarter(pid){
  var p = byId[pid];
  if (!p) return aNo('That player is not in the selected gameweek\'s data.');
  var rows = histFor(p);
  if (!rows.length) return aNoHist(p);
  var r = rows[rows.length - 1];
  var season = seasonLabel(r[0]);
  if (!r[5] && !r[2]){
    return aNo('The card records no starts and no minutes for ' + histName(p) + ' in <b>' + season +
      '</b>, so the rule cannot be applied.');
  }
  if (!r[5]){
    return aNo('The card records <b>0 starts</b> for ' + histName(p) + ' in <b>' + season +
      '</b> (' + r[2].toLocaleString('en-GB') + ' minutes), so it cannot tell me whether he is a regular starter.');
  }
  var perStart = r[2] / r[5];
  var verdict = r[5] >= 25;
  return '<div class="ansh">' + (verdict
      ? '<b>Yes</b> — by this card\'s rule, ' + histName(p) + ' was a regular starter in <b>' + season + '</b>.'
      : '<b>No</b> — by this card\'s rule, ' + histName(p) + ' was not a regular starter in <b>' + season + '</b>.') +
    '</div>' +
    '<div class="ansp">The rule: <b>25 starts or more</b> in his most recent completed season. He started <b>' +
      r[5] + '</b> games, played <b>' + r[2].toLocaleString('en-GB') + '</b> minutes, and averaged <b>' +
      perStart.toFixed(0) + '</b> minutes per start.</div>' +
    aSrc('Read from <b>history_past</b>: <b>starts</b> and <b>minutes</b> for <b>' + season + '</b>. ' +
      'Minutes per start is those two divided. The 25 is the rule above, not a figure from the card.');
}

/* ---- compare two players' completed seasons ---- */
function askHistCmp(pidA, pidB){
  var a = byId[pidA], b = byId[pidB];
  if (!a || !b) return aNo('Pick two players from the lists first.');
  if (a.i === b.i) return aNo('Those are the same player. Pick a different one for the second list.');
  var ra = histFor(a), rb = histFor(b);
  var miss = [];
  if (!ra.length) miss.push(histName(a));
  if (!rb.length) miss.push(histName(b));
  if (miss.length){
    return aNo('The card carries <b>no completed-season history</b> for ' + miss.join(' or ') +
      ', so there is nothing to compare.');
  }
  var mapA = {}, mapB = {};
  ra.forEach(function(x){ mapA[x[0]] = x; });
  rb.forEach(function(x){ mapB[x[0]] = x; });
  var years = Object.keys(mapA).concat(Object.keys(mapB)).map(Number)
    .filter(function(v, i, arr){ return arr.indexOf(v) === i; })
    .sort(function(x, y){ return y - x; }).slice(0, 5);
  var body = years.map(function(y){
    var x = mapA[y], z = mapB[y];
    return [
      '<b>' + seasonLabel(y) + '</b>',
      x ? '<span class="hi">' + x[1] + '</span>' : '\u2014',
      x ? x[2].toLocaleString('en-GB') : '\u2014',
      z ? '<span class="hi">' + z[1] + '</span>' : '\u2014',
      z ? z[2].toLocaleString('en-GB') : '\u2014'
    ];
  });
  var common = years.filter(function(y){ return mapA[y] && mapB[y]; });
  var sum = function(map, idx){ return common.reduce(function(t, y){ return t + map[y][idx]; }, 0); };
  var summary = common.length
    ? 'In the ' + common.length + ' season' + (common.length === 1 ? '' : 's') + ' both appear in: <b>' +
      esc(a.n) + '</b> ' + sum(mapA, 1) + ' points from ' + sum(mapA, 2).toLocaleString('en-GB') + ' minutes; <b>' +
      esc(b.n) + '</b> ' + sum(mapB, 1) + ' points from ' + sum(mapB, 2).toLocaleString('en-GB') + ' minutes.'
    : 'They have no completed season in common in the card.';
  return '<div class="ansh">' + esc(a.n) + ' against ' + esc(b.n) + ' by completed season.</div>' +
    '<div class="ansp">' + summary + '</div>' +
    aTbl('t-hist3', ['Season', esc(a.n) + ' pts', esc(a.n) + ' mins', esc(b.n) + ' pts', esc(b.n) + ' mins'], body) +
    '<div class="ansp">Most recent ' + years.length + ' season' + (years.length === 1 ? '' : 's') +
      ' in the card; a dash is a season the card has no row for.</div>' +
    aSrc('Read from <b>history_past</b> for both players: <b>total_points</b> and <b>minutes</b> per season. ' +
      'The shared-season totals are those rows added up.');
}


/* ---- reading the question ---- */
/* Arabic club spellings, so a question typed in Arabic still finds a team the card carries in English. */
var TEAM_AR = {
  'Arsenal': ['ارسنال', 'ارسنل'],
  'Aston Villa': ['استون فيلا', 'فيلا'],
  'Bournemouth': ['بورنموث', 'بورنماوث'],
  'Brentford': ['برينتفورد'],
  'Brighton': ['برايتون'],
  'Chelsea': ['تشيلسي', 'تشلسي'],
  'Coventry City': ['كوفنتري', 'كوفنترى'],
  'Crystal Palace': ['كريستال بالاس', 'بالاس', 'كريستال'],
  'Everton': ['ايفرتون'],
  'Fulham': ['فولهام'],
  'Hull City': ['هال سيتي', 'هال'],
  'Ipswich Town': ['ابسويتش', 'ايبسويتش'],
  'Leeds': ['ليدز', 'ليدس'],
  'Liverpool': ['ليفربول'],
  'Man City': ['مان سيتي', 'مانشستر سيتي', 'السيتي'],
  'Man Utd': ['مان يونايتد', 'مانشستر يونايتد', 'اليونايتد'],
  'Newcastle': ['نيوكاسل'],
  "Nott'm Forest": ['نوتنغهام', 'نوتنجهام', 'فورست'],
  'Spurs': ['توتنهام', 'سبيرز'],
  'Sunderland': ['سندرلاند', 'سندرلند']
};
function askTeamsIn(s){
  var hits = [];
  teamList().forEach(function(t){
    var n = arNorm(t);
    if (n && s.indexOf(n) !== -1){ hits.push({t: t, len: n.length}); return; }
    var al = TEAM_AR[t] || [];
    for (var i = 0; i < al.length; i++){
      var a = arNorm(al[i]);
      if (a && s.indexOf(a) !== -1){ hits.push({t: t, len: a.length}); return; }
    }
  });
  hits.sort(function(a, b){ return b.len - a.len; });
  return hits.map(function(x){ return x.t; });
}
function askPlayersIn(s){
  var hits = [];
  askList().forEach(function(p){
    var n = arNorm(p.n);
    if (n && s.indexOf(n) !== -1) hits.push({p: p, len: n.length});
  });
  if (!hits.length){
    askList().forEach(function(p){
      var parts = arNorm(p.n).split(' ').filter(Boolean);
      var last = parts.length ? parts[parts.length - 1] : '';
      if (last.length >= 4 && s.indexOf(last) !== -1) hits.push({p: p, len: last.length});
    });
  }
  hits.sort(function(a, b){ return b.len - a.len; });
  var seen = {}, out = [];
  hits.forEach(function(h){
    if (seen[h.p.i]) return;
    seen[h.p.i] = 1;
    out.push(h.p);
  });
  return out;
}
function askFindPlayer(s){
  var best = null, bestLen = 0;
  askList().forEach(function(p){
    var n = arNorm(p.n);
    if (n && n.length > bestLen && s.indexOf(n) !== -1){ best = p; bestLen = n.length; }
  });
  if (best) return best;
  askList().forEach(function(p){
    var parts = arNorm(p.n).split(' ').filter(Boolean);
    var last = parts.length ? parts[parts.length - 1] : '';
    if (last.length >= 4 && last.length > bestLen && s.indexOf(last) !== -1){ best = p; bestLen = last.length; }
  });
  return best;
}
function askFindMatch(s){
  var teams = askTeamsIn(s);
  var found = null, n = 0;
  (DATA.matches || []).forEach(function(m){
    if (!m || !m.fixture_id) return;
    var both = teams.indexOf(m.home_team) !== -1 && teams.indexOf(m.away_team) !== -1;
    var one = teams.indexOf(m.home_team) !== -1 || teams.indexOf(m.away_team) !== -1;
    if (both){ found = m.fixture_id; n = 2; }
    else if (one && n < 2){ if (found !== m.fixture_id && found !== null) n = 3; else { found = m.fixture_id; n = Math.max(n, 1); } }
  });
  return (n === 2 || n === 1) ? found : null;
}
function askPosFrom(s){
  if (/(goalkeeper|keeper|goalie|gkp)/.test(s)) return 'GKP';
  if (/(defender|defence|defense|centre back|center back|full back)/.test(s)) return 'DEF';
  if (/(midfielder|midfield)/.test(s)) return 'MID';
  if (/(forward|striker|attacker|front man|fwd)/.test(s)) return 'FWD';
  return null;
}
function askSel(id){
  var el = document.getElementById(id);
  return el ? el.value : '';
}
function askParse(text){
  var s = arNorm(text);
  if (!s) return null;
  var pl = askFindPlayer(s);
  var teams = askTeamsIn(s);
  var team = teams.length === 1 ? teams[0] : null;
  var pos = askPosFrom(s);
  var R = function(o){ o.fromText = true; return o; };
  if (/(history|histor|past season|by season|over the seasons|two players|head to head)/.test(s) && /(compare|versus| vs |against)/.test(s)){
    var two = askPlayersIn(s);
    return R({kind: 'hcmp', pid: two[0] ? two[0].i : null, pid2: two[1] ? two[1].i : null});
  }
  if (/(regular|starter|starts every|first team|started every)/.test(s)) return R({kind: 'starter', pid: pl ? pl.i : null});
  if (/(minutes|mins)/.test(s) && /(season|year|each|by season)/.test(s)) return R({kind: 'mins', pid: pl ? pl.i : null});
  if (/(last season|previous season|last year|last campaign|points last)/.test(s)) return R({kind: 'last', pid: pl ? pl.i : null});
  if (/(captain|armband|triple)/.test(s)) return R({kind: 'cap'});
  if (/(fixture run|hardest run|easiest run|fixtures|run of|wave)/.test(s)) return R({kind: 'wave'});
  if (/(value|per million|points per|cheapest per)/.test(s)) return R({kind: 'value'});
  if (/(injur|injured|injuries|out for)/.test(s)){
    var fx = askFindMatch(s);
    if (fx) return R({kind: 'inj', fx: fx});
    if (team) return R({kind: 'team', team: team});
    return R({kind: 'inj', fx: null});
  }
  if (/(news|flag|flags|doubt|doubtful|available|fitness)/.test(s)) return R({kind: 'team', team: team});
  if (/(cheaper|alternative|replace|instead of|backup)/.test(s)) return R({kind: 'alt', pid: pl ? pl.i : null});
  if (pos) return R({kind: 'pos', pos: pos});
  if (/(best player|top player|highest|best pick)/.test(s)) return R({kind: 'best'});
  return null;
}
/* A chip carries its subject; a typed question must resolve its own, so a name the card does not
   carry is refused instead of being swapped for whatever the picker happened to show. */
function askResolve(req){
  if (!req) return null;
  var r = {kind: req.kind, pos: req.pos, pid: req.pid, team: req.team, fx: req.fx, text: req.text, fromText: req.fromText};
  if (r.fromText) return r;
  if (r.kind === 'pos' && !r.pos) r.pos = askSel('askPos') || 'MID';
  if (r.kind === 'alt' && !r.pid){
    var pv = parseInt(askSel('askPlayer'), 10);
    r.pid = byId[pv] ? pv : (RANKED[0] ? RANKED[0].i : null);
  }
  if (r.kind === 'team' && !r.team) r.team = askSel('askTeam') || (teamList()[0] || null);
  if (r.kind === 'inj' && !r.fx){
    var fv = parseInt(askSel('askMatch'), 10);
    r.fx = isNaN(fv) ? null : fv;
  }
  if ((r.kind === 'last' || r.kind === 'mins' || r.kind === 'starter' || r.kind === 'hcmp') && !r.pid){
    var hv = parseInt(askSel('askPlayer'), 10);
    r.pid = byId[hv] ? hv : (RANKED[0] ? RANKED[0].i : null);
  }
  if (r.kind === 'hcmp' && !r.pid2){
    var h2 = parseInt(askSel('askPlayer2'), 10);
    r.pid2 = byId[h2] ? h2 : null;
  }
  return r;
}
function askDispatch(req){
  if (!req || req.kind === 'none'){
    return aNo(req && req.text ? 'The question \u201c' + esc(req.text) + '\u201d is not one of the ones this tab answers.' : null);
  }
  var r = askResolve(req);
  if (r.fromText){
    if (r.kind === 'pos' && !r.pos) return aNo('I could not find a position in that question. Try: best 3 defenders.');
    if (r.kind === 'alt' && !r.pid) return aNo('That player is not in the card. Names are spelled as they are on the tab \u2014 e.g. "cheaper alternative to Saka" \u2014 or pick the player from the list.');
    if (r.kind === 'team' && !r.team) return aNo('That team is not in the card. Names are as they are on the tab \u2014 e.g. "team news for Arsenal" \u2014 or pick the team from the list.');
    if (r.kind === 'inj' && !r.fx) return aNo('I could not find that fixture. Name both sides as they are on the card, or pick a fixture from the list.');
    if ((r.kind === 'last' || r.kind === 'mins' || r.kind === 'starter') && !r.pid)
      return aNo('That player is not in the card. Names are spelled as they are on the tab, or pick the player from the list.');
    if (r.kind === 'hcmp' && (!r.pid || !r.pid2))
      return aNo('Name both players as they are on the tab, or pick them from the two player lists.');
  }
  if (r.kind === 'cap') return askCaptain();
  if (r.kind === 'pos') return askPos(r.pos);
  if (r.kind === 'alt') return askAlt(r.pid);
  if (r.kind === 'team') return askTeam(r.team);
  if (r.kind === 'inj') return askMatchInj(r.fx);
  if (r.kind === 'wave') return askWave();
  if (r.kind === 'value') return askValue();
  if (r.kind === 'best') return askBest();
  if (r.kind === 'last') return askLastSeason(r.pid);
  if (r.kind === 'mins') return askMinutes(r.pid);
  if (r.kind === 'starter') return askStarter(r.pid);
  if (r.kind === 'hcmp') return askHistCmp(r.pid, r.pid2);
  return aNo();
}
function askRun(){
  if (!askLast) return aIntro();
  return askDispatch(askLast);
}

/* ---- the tab itself ---- */
var ASK_AVATAR = '__ASK_AVATAR__';
var ASK_CHIPS = [
  {kind: 'cap', label: "Who's the captain?"},
  {kind: 'pos', label: 'Best 3 in a position'},
  {kind: 'alt', label: 'Cheaper alternative'},
  {kind: 'team', label: 'Team news'},
  {kind: 'inj', label: 'Injuries in a fixture'},
  {kind: 'wave', label: 'Hardest fixture run'},
  {kind: 'value', label: 'Best value for the price'},
  {kind: 'last', label: "Last season's points"},
  {kind: 'mins', label: 'Minutes by season'},
  {kind: 'starter', label: 'Regular starter?'},
  {kind: 'hcmp', label: 'Compare two histories'}
];
function renderAsk(){
  var list = askList();
  var posOpts = [['MID', 'Midfielders'], ['FWD', 'Forwards'], ['DEF', 'Defenders'], ['GKP', 'Goalkeepers']].map(function(x){
    return '<option value="' + x[0] + '">' + x[1] + '</option>';
  }).join('');
  var teamOpts = teamList().map(function(t){
    return '<option value="' + esc(t) + '">' + esc(t) + '</option>';
  }).join('');
  var matchOpts = (DATA.matches || []).filter(function(m){ return m && m.fixture_id; }).map(function(m){
    return '<option value="' + m.fixture_id + '">' + esc(m.home_team) + ' v ' + esc(m.away_team) + '</option>';
  }).join('');
  var playerOpts = askByEp(list).map(function(p){
    return '<option value="' + p.i + '">' + esc(p.n) + ' \u2014 ' + esc(p.t) + '</option>';
  }).join('');
  var playerOpts2 = askByEp(list).slice(1).map(function(p){
    return '<option value="' + p.i + '">' + esc(p.n) + ' \u2014 ' + esc(p.t) + '</option>';
  }).join('');

  var chips = ASK_CHIPS.map(function(c){
    return '<button class="askchip" type="button" data-ask="' + c.kind + '">' + c.label + '</button>';
  }).join('');

  var stale = (!isUp())
    ? '<p class="note" style="margin-top:0">You are on <b>GW' + state.gw + '</b>, which is complete. Questions use the ' +
      'forecast week <b>GW' + dataGw + '</b>, the numbers the other tabs show.</p>'
    : '';

  return '<section class="layout">' +
    '<section class="card askcard">' +
      '<div class="card-head askhead">' +
        '<div class="askid">' +
          '<img class="askav" src="' + ASK_AVATAR + '" alt="">' +
          '<div class="askidtx"><div class="asknm">Guardiola</div>' +
            '<div class="asksub">Card assistant \u00b7 GW' + dataGw + '</div></div>' +
        '</div>' +
        '<span class="chip">Forecast data</span>' +
      '</div>' +
      '<div class="aimode" id="aimode" role="group" aria-label="Answer mode">' +
        '<button type="button" data-ai="0" class="' + (aiMode ? '' : 'on') + '">Card</button>' +
        '<button type="button" data-ai="1" class="' + (aiMode ? 'on' : '') + '">AI</button>' +
      '</div>' +
      (aiMode
        ? '<p class="note" style="margin-top:0;margin-bottom:12px">AI mode sends your question, and only the slice of ' +
          'card data that matches it, to Google\u2019s Gemini API with your own key. Those answers come from a model ' +
          'and are labelled as such.</p>'
        : '<p class="note" style="margin-top:0;margin-bottom:12px">Answers are read from the numbers on this card, ' +
          'and each one lists the fields it was built from.</p>') +
      stale +
      '<div class="askrow">' +
        '<div class="askin">' +
          '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="M16.5 16.5L21 21"/></svg>' +
          '<input id="askq" type="text" autocomplete="off" spellcheck="false" aria-label="Question" placeholder="Ask something\u2026">' +
        '</div>' +
        '<button class="askgo" id="askgo" type="button">Ask</button>' +
      '</div>' +
      '<div class="askchips" id="askchips">' + chips + '</div>' +
      '<div class="asksel">' +
        '<div class="fk"><label for="askPos">Position</label><select id="askPos">' + posOpts + '</select></div>' +
        '<div class="fk"><label for="askPlayer">Player</label><select id="askPlayer">' + playerOpts + '</select></div>' +
        '<div class="fk"><label for="askPlayer2">Player 2</label><select id="askPlayer2">' + playerOpts2 + '</select></div>' +
        '<div class="fk"><label for="askTeam">Team</label><select id="askTeam">' + teamOpts + '</select></div>' +
        '<div class="fk"><label for="askMatch">Fixture</label><select id="askMatch">' + (matchOpts || '<option value="">\u2014</option>') + '</select></div>' +
      '</div>' +
      '<div id="askout">' + (aiMode ? aiPanel() : askRun()) + '</div>' +
    '</section>' +
    '<aside class="card askhow">' +
      '<div class="card-head"><h2>How it answers</h2><span class="chip ghost">Rules, not guesses</span></div>' +
      '<ul>' +
        '<li>It reads the <b>same payload</b> the card runs on: this gameweek\u2019s numbers, the card\u2019s XI, the team flags and the fixture wave.</li>' +
        '<li>Every number in an answer is read from the card \u2014 nothing is generated outside the payload.</li>' +
        '<li>Completed seasons come from the same payload: the FPL element summary for each player. A player with no history in the card is told so, not scored zero.</li>' +
        '<li>A question outside the seven, or one the data cannot answer, gets <b>I don\u2019t know</b> rather than a guess.</li>' +
        '<li>Each answer lists the fields it was built from, and a computed column shows its two inputs beside it.</li>' +
        '<li>The forecast numbers themselves are untouched: this tab only reads, and changes nothing on the other tabs.</li>' +
      '</ul>' +
      '<div class="asklegend">' + ASK_FIELDS +
        '<div class="askcredit">Photo: Steffen Pr\u00f6\u00dfdorf / Wikimedia Commons, CC BY-SA 4.0 (cropped and resized).</div>' +
      '</div>' +
    '</aside>' +
  '</section>';
}

function askShow(req){
  askLast = askResolve(req) || req;
  var out = document.getElementById('askout');
  if (out) out.innerHTML = askRun();
  if (out && window.innerWidth < 821 && out.scrollIntoView) out.scrollIntoView({block: 'nearest', behavior: 'smooth'});
}
function wireAsk(){
  aiLoadKey();
  var inp = document.getElementById('askq');
  var go = document.getElementById('askgo');
  var chips = document.getElementById('askchips');
  var mode = document.getElementById('aimode');
  if (mode) mode.addEventListener('click', function(e){
    var b = e.target.closest('button[data-ai]');
    if (!b) return;
    var next = b.getAttribute('data-ai') === '1';
    if (next === aiMode) return;
    aiMode = next;
    aiErr = null;
    render();
  });
  aiWirePanel();
  if (go && inp){
    go.addEventListener('click', function(){
      var t = inp.value.trim();
      if (!t){ askShow({kind: 'none'}); return; }
      if (aiMode){ aiAsk(t); return; }
      askShow(askParse(t) || {kind: 'none', text: t});
    });
    inp.addEventListener('keydown', function(e){
      if (e.key === 'Enter'){
        e.preventDefault();
        go.click();
      }
    });
  }
  if (chips) chips.addEventListener('click', function(e){
    var b = e.target.closest('button[data-ask]');
    if (!b) return;
    var k = b.getAttribute('data-ask');
    if (aiMode){
      var lbl = b.textContent;
      if (inp) inp.value = lbl;
      aiAsk(lbl);
      return;
    }
    if (k === 'pos') askShow({kind: 'pos', pos: askSel('askPos')});
    else if (k === 'alt') askShow({kind: 'alt', pid: parseInt(askSel('askPlayer'), 10)});
    else if (k === 'team') askShow({kind: 'team', team: askSel('askTeam')});
    else if (k === 'inj') askShow({kind: 'inj', fx: parseInt(askSel('askMatch'), 10)});
    else if (k === 'last' || k === 'mins' || k === 'starter') askShow({kind: k, pid: parseInt(askSel('askPlayer'), 10)});
    else if (k === 'hcmp') askShow({kind: 'hcmp', pid: parseInt(askSel('askPlayer'), 10), pid2: parseInt(askSel('askPlayer2'), 10)});
    else askShow({kind: k});
  });
}

/* ---------------- player comparison ---------------- */
function cmpFmt(v, dp){
  if (v === null || v === undefined || isNaN(v)) return '\u2014';
  var r = Math.round(v * Math.pow(10, dp)) / Math.pow(10, dp);
  if (r === 0) return '\u00b1' + (0).toFixed(dp);
  return (r > 0 ? '+' : '\u2212') + Math.abs(r).toFixed(dp);
}
function cmpOpp(p){
  if (!p.o) return '\u2014';
  return esc(p.o) + ' <span class="w">(' + (p.ha === 'home' ? 'H' : 'A') + ')</span>';
}
function cmpForm(p){
  return (typeof p.fi === 'number') ? String(Math.round(p.fi)) : '\u2014';
}
function cmpBtnHTML(p){
  if (!isUp()) return '';
  return '<button class="cmpbtn' + ((cmpOpen || state.compare) ? ' on' : '') + '" id="cmpbtn" type="button">Compare</button>';
}
function cmpTable(a, b){
  var rows = [];
  var add = function(k, va, vb, d, dir, unit, sfx){
    rows.push({k: k, a: va, b: vb, d: d, dir: dir, unit: unit, sfx: sfx || ''});
  };
  add('Expected points', p2(a.ep), p2(b.ep), b.ep - a.ep, 1, 2);
  add('Minutes', f1(a.em), f1(b.em), b.em - a.em, 1, 1);
  add('P(60+)', pctTxt(a.p60), pctTxt(b.p60), (b.p60 - a.p60) * 100, 1, 0, '%');
  var dfa = (typeof a.df === 'number') ? a.df : null, dfb = (typeof b.df === 'number') ? b.df : null;
  add('Opponent', cmpOpp(a), cmpOpp(b), (dfa !== null && dfb !== null) ? dfb - dfa : null, -1, 0);
  add('Price', aPrice(a.pr), aPrice(b.pr), b.pr - a.pr, -1, 1, 'm');
  var fa = (typeof a.fi === 'number') ? a.fi : null, fb = (typeof b.fi === 'number') ? b.fi : null;
  add('Form', cmpForm(a), cmpForm(b), (fa !== null && fb !== null) ? fb - fa : null, 1, 0);

  var body = rows.map(function(r){
    var dTxt = '\u2014', cls = 'flat';
    if (r.d !== null && !isNaN(r.d)){
      dTxt = cmpFmt(r.d, r.unit) + r.sfx;
      if (Math.round(r.d * Math.pow(10, r.unit)) !== 0) cls = (r.d * r.dir > 0) ? 'good' : 'bad';
    }
    return '<div class="cr"><span class="k">' + r.k + '</span><span class="v">' + r.a + '</span>' +
      '<span class="v">' + r.b + '</span><span class="d ' + cls + '">' + dTxt + '</span></div>';
  }).join('');

  var head = '<div class="ch"><span class="k">Comparison</span>' +
    '<span class="p">' + esc(a.n) + '<span>' + esc(a.t) + ' \u00b7 ' + esc(a.p) + '</span></span>' +
    '<span class="p">' + esc(b.n) + '<span>' + esc(b.t) + ' \u00b7 ' + esc(b.p) + '</span></span>' +
    '<span class="k" style="text-align:right">Diff</span></div>';

  return '<div class="cmptbl">' + head + body + '</div>' +
    '<p class="cmpnote">Diff = second player \u2212 first. Green favours the second, red the first. ' +
    'In the opponent row the number is the fixture difficulty (1 easiest, 5 hardest); form is 0 to 100 ' +
    'within the position. Every one of them is a card field.</p>';
}
function cmpPanel(p){
  if (!isUp()) return '';
  var q = (state.compare && byId[state.compare]) ? byId[state.compare] : null;
  if (q && q.i === p.i) q = null;
  var h = '';
  if (cmpOpen || q){
    var opts = '<option value="">Pick a player\u2026</option>' +
      RANKED.filter(function(x){ return x.i !== p.i; }).map(function(x){
        return '<option value="' + x.i + '"' + (q && q.i === x.i ? ' selected' : '') + '>' +
          esc(x.n) + ' \u2014 ' + esc(x.t) + '</option>';
      }).join('');
    h += '<div class="cmpbar"><label for="cmpsel">Compare with</label>' +
      '<select id="cmpsel">' + opts + '</select>' +
      (q ? '<button class="cmpx" id="cmpx" type="button" aria-label="Clear comparison">\u00d7</button>' : '') +
      '</div>';
  }
  if (q) h += cmpTable(p, q);
  return h;
}
function wireCompare(){
  var b = document.getElementById('cmpbtn');
  if (b) b.addEventListener('click', function(){
    cmpOpen = !cmpOpen;
    if (!cmpOpen) state.compare = null;
    render();
    var s = document.getElementById('cmpsel');
    if (s) s.focus();
  });
  var s = document.getElementById('cmpsel');
  if (s) s.addEventListener('change', function(){
    var v = parseInt(this.value, 10);
    state.compare = isNaN(v) ? null : v;
    writeHash();
    render();
  });
  var x = document.getElementById('cmpx');
  if (x) x.addEventListener('click', function(){
    state.compare = null;
    writeHash();
    render();
  });
}


/* ---------------- AI mode: a model answers, clearly marked as such ---------------- */
/* The key is the reader's own: it lives in this browser's localStorage, is never written into the
   file, and is sent to nobody but Google's API.  Card mode never touches any of this. */
var AI_MODELS = [
  {id: 'gemini-helium', label: 'Gemini Helium'},
  {id: 'gemini-4-hydrogen', label: 'Gemini Hydrogen'}
];
var AI_MODEL = AI_MODELS[0].id;
var AI_KEY_STORE = 'fpl_card_ai_key';
var aiMode = false, aiKey = null, aiBusy = false, aiAnswer = null, aiErr = null, aiSent = null;

function aiLoadKey(){
  try {
    var v = window.localStorage.getItem(AI_KEY_STORE);
    if (v) aiKey = v;
  } catch (e) { /* private mode or a blocked store */ }
}
function aiSaveKey(v){
  aiKey = v || null;
  try {
    if (v) window.localStorage.setItem(AI_KEY_STORE, v);
    else window.localStorage.removeItem(AI_KEY_STORE);
  } catch (e) { /* the key still works for this page view */ }
}
function aiKeyMask(k){
  if (!k) return '';
  return k.length <= 8 ? '••••' : k.slice(0, 4) + '••••' + k.slice(-4);
}

/* ---- the slice of the card that goes with the question ---- */
function aiSlicePlayer(p){
  var o = {id: p.i, name: p.n, team: p.t, pos: p.p, price: p.pr, opponent: p.o, venue: p.ha,
    exp_minutes: p.em, p_play_60: p.p60, p_scores: p.pg, p_assists: p.pa, p_goal_or_assist: p.pga,
    exp_points: p.ep, clean_sheet: p.cs, difficulty: p.df, form: p.fi, status: p.st, news: p.news};
  var h = histFor(p);
  if (h.length){
    o.seasons = h.map(function(x){
      return {season: seasonLabel(x[0]), points: x[1], minutes: x[2], goals: x[3], assists: x[4],
        starts: x[5], start_price: x[6] / 10, end_price: x[7] / 10};
    });
  } else {
    o.seasons = null;
    o.no_history = true;
  }
  return o;
}
function aiSlice(q){
  var s = arNorm(q);
  var players = askPlayersIn(s);
  var teams = askTeamsIn(s);
  var fx = askFindMatch(s);
  var pos = askPosFrom(s);
  var out = {
    gameweek: dataGw,
    deadline: (M.team_news && M.team_news.deadline_local) || null,
    team_news_pulled: (M.team_news && M.team_news.pulled_local) || null,
    units: 'price in £m; probabilities are 0-1; ep = expected points for this gameweek'
  };
  if (players.length){
    out.players = players.slice(0, 3).map(aiSlicePlayer);
  }
  if (teams.length){
    out.teams = teams.slice(0, 2).map(function(t){
      var rows = ((M.team_news && M.team_news.teams) || {})[t] || [];
      var rating = (DATA.teams || []).filter(function(x){ return x.t === t; })[0] || null;
      return {
        team: t,
        ratings: rating ? {attack: rating.att, defence: rating.def, matches: rating.m} : null,
        flags: rows.slice(0, 10).map(function(r){ return {player: r.n, pos: r.p, status: r.lab, chance: r.ch, note: r.note, price: r.price}; }),
        flagged_count: rows.length,
        wave: waveFor(t).map(function(x){ return {gw: x.gw, opponent: x.opp, venue: x.ha, difficulty: x.dd}; })
      };
    });
  }
  if (fx){
    (DATA.matches || []).forEach(function(m){
      if (m && m.fixture_id === fx){
        out.fixture = {home: m.home_team, away: m.away_team, kickoff: kickoffISO(m),
          xg_home: m.expected_goals_home, xg_away: m.expected_goals_away,
          p_home: m.p_home_win, p_draw: m.p_draw, p_away: m.p_away_win,
          cs_home: m.p_home_clean_sheet, cs_away: m.p_away_clean_sheet,
          likely_score: m.most_likely_scoreline, likely_prob: m.most_likely_scoreline_probability};
      }
    });
  }
  if (pos && !players.length){
    out.players_by_position = askByEp(askList().filter(function(p){ return p.p === pos; })).slice(0, 12).map(function(p){
      return {name: p.n, team: p.t, price: p.pr, exp_points: p.ep, exp_minutes: p.em, p_60: p.p60, difficulty: p.df};
    });
  }
  if (!players.length && !teams.length && !fx && !pos){
    out.top_by_expected_points = askByEp(askList()).slice(0, 12).map(function(p){
      return {name: p.n, team: p.t, pos: p.p, price: p.pr, exp_points: p.ep, exp_minutes: p.em, p_60: p.p60, difficulty: p.df};
    });
    if (M.dream && M.dream.gw === dataGw){
      out.card_xi = {formation: M.dream.formation, captain: M.dream.cap_name,
        eleven_points: M.dream.xp11, with_captain: M.dream.xp_cap, spend: M.dream.spend};
    }
  }
  return out;
}
function kickoffISO(m){
  if (!m || !m.kickoff_utc) return null;
  return m.kickoff_utc;
}

/* ---- the request ---- */
function aiAsk(question){
  var q = (question || '').trim();
  if (!q) return;
  if (!aiKey){
    aiErr = 'Add your Gemini API key first. Nothing is sent without it.';
    aiAnswer = null;
    aiRefresh();
    return;
  }
  var slice = aiSlice(q);
  var data = JSON.stringify(slice);
  if (data.length > 14000) data = data.slice(0, 14000) + '…';
  aiSent = {kb: Math.round(data.length / 102.4) / 10, json: data};
  var prompt = 'You are answering questions about one Fantasy Premier League gameweek card. ' +
    'Use only the JSON data below. If the answer is not in it, say exactly: "Not in the card data." ' +
    'Never estimate, round from memory, or add outside facts. Answer in at most three sentences, in English, ' +
    'and name the numbers you used. The card\'s own figures: ep is expected points for the gameweek, ' +
    'p60 is the chance of playing 60 minutes, difficulty is 1 (easiest) to 5 (hardest), price is in £m, ' +
    'probabilities are 0 to 1. If a player has no_history, the card has no completed seasons for him: ' +
    'do not treat that as zero.\n\nDATA:\n' + data + '\n\nQUESTION: ' + q;
  aiBusy = true;
  aiErr = null;
  aiAnswer = null;
  aiRefresh();
  var url = 'https://generativelanguage.googleapis.com/v1beta/models/' + AI_MODEL + ':generateContent';
  fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'x-goog-api-key': aiKey},
    body: JSON.stringify({
      contents: [{role: 'user', parts: [{text: prompt}]}],
      generationConfig: {temperature: 0.2, maxOutputTokens: 512}
    })
  }).then(function(r){
    return r.text().then(function(t){
      var body = null;
      try { body = JSON.parse(t); } catch (e) { body = null; }
      if (!r.ok){
        var msg = (body && body.error && body.error.message) ? body.error.message : ('HTTP ' + r.status);
        throw new Error(msg);
      }
      var cand = body && body.candidates && body.candidates[0];
      var parts = (cand && cand.content && cand.content.parts) || [];
      var text = parts.map(function(x){ return x.text || ''; }).join('').trim();
      if (!text) throw new Error('The model returned an empty answer.');
      return text;
    });
  }).then(function(text){
    aiAnswer = text;
    aiBusy = false;
    aiRefresh();
  }).catch(function(err){
    aiBusy = false;
    aiErr = (err && err.message) ? err.message : 'The request failed.';
    aiRefresh();
  });
}

/* ---- the panel ---- */
function aiEscape(t){
  return esc(t).replace(/\n/g, '<br>');
}
function aiPanel(){
  var h = '';
  if (!aiKey){
    h += '<div class="aikeybox">' +
      '<div class="aikeyhead">AI mode needs your own Gemini API key</div>' +
      '<p class="aikeynote">Paste a key from Google AI Studio. It is kept in this browser only ' +
        '(localStorage), never written into this file, and sent to no one but Google\'s API. ' +
        'Anyone using this browser profile could read it, so treat it as a shared secret.</p>' +
      '<div class="aikeyrow">' +
        '<input id="aikey" type="password" autocomplete="off" spellcheck="false" placeholder="AIza…" aria-label="Gemini API key">' +
        '<button class="aikeybtn" id="aikeysave" type="button">Save key</button>' +
      '</div>' +
      '<div class="aikeyfoot">Model: ' + AI_MODELS.map(function(m){
        return '<button type="button" class="aimodel' + (m.id === AI_MODEL ? ' on' : '') + '" data-model="' + m.id + '">' + m.label + '</button>';
      }).join('') + '</div>' +
      '</div>';
    return h;
  }
  h += '<div class="aibar">' +
    '<span class="aion">AI mode · ' + esc((AI_MODELS.filter(function(m){ return m.id === AI_MODEL; })[0] || {}).label || AI_MODEL) + '</span>' +
    '<span class="aikeyok">key ' + esc(aiKeyMask(aiKey)) + '</span>' +
    '<button type="button" class="aiclear" id="aikeyclear">Remove key</button>' +
    '</div>';
  if (aiBusy) h += '<div class="aiwait">Asking the model…</div>';
  if (aiErr) h += '<div class="ansno"><b>The request did not go through.</b> ' + esc(aiErr) + '</div>';
  if (aiAnswer){
    h += '<div class="aians">' +
      '<div class="aibadge">Answer from a model, not from the card</div>' +
      '<div class="aitext">' + aiEscape(aiAnswer) + '</div>' +
      (aiSent ? '<div class="aisent">Context sent: ' + aiSent.kb + ' KB of card data for this question, and nothing else from the page.</div>' : '') +
      '</div>';
  }
  if (!aiAnswer && !aiBusy && !aiErr){
    h += '<div class="ansp">Ask anything about this gameweek. The model only sees the slice of card data that ' +
      'matches your question, and is told to answer from it or say it is not there.</div>';
  }
  return h;
}
function aiRefresh(){
  var out = document.getElementById('askout');
  if (out) out.innerHTML = aiPanel();
  aiWirePanel();
}
function aiWirePanel(){
  var save = document.getElementById('aikeysave');
  var inp = document.getElementById('aikey');
  if (save && inp){
    save.addEventListener('click', function(){
      var v = inp.value.trim();
      if (!v){ inp.focus(); return; }
      aiSaveKey(v);
      aiRefresh();
    });
    inp.addEventListener('keydown', function(e){
      if (e.key === 'Enter'){ e.preventDefault(); save.click(); }
    });
  }
  var clear = document.getElementById('aikeyclear');
  if (clear) clear.addEventListener('click', function(){
    aiSaveKey(null);
    aiAnswer = null;
    aiErr = null;
    aiRefresh();
  });
  var models = document.querySelectorAll('.aimodel');
  for (var i = 0; i < models.length; i++){
    models[i].addEventListener('click', function(){
      AI_MODEL = this.getAttribute('data-model');
      aiAnswer = null;
      aiErr = null;
      aiRefresh();
    });
  }
}

"""

ASK_AVATAR = 'data:image/jpeg;base64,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'


def add_ask_tab(html):
    """Add the ask tab and the player comparison to a card that patch() already finished."""
    assert 'id="askq"' not in html, 'card already carries the ask tab'

    def sub(old, new, n=1):
        assert html.count(old) == n, 'ask anchor count %d (want %d): %s' % (html.count(old), n, old[:80])
        return html.replace(old, new)

    tab = ('      <button class="tab" type="button" role="tab" data-mode="picks" '
           'aria-selected="false">Top picks</button>')
    html = sub(tab, tab + '\n      <button class="tab" type="button" role="tab" data-mode="ask" '
                          'aria-selected="false">Ask</button>')

    html = sub('if (["player","match","team","picks"].indexOf(mode) !== -1) state.mode = mode;',
               'if (["player","match","team","picks","ask"].indexOf(mode) !== -1) state.mode = mode;')

    html = sub('  sortKey: "ep"\n};', '  sortKey: "ep",\n  compare: null\n};')
    html = sub('function readHash(){',
               'var dataGw = UPCOMING;      /* the gameweek DATA.players actually holds */\n'
               'var cmpOpen = false;        /* the comparison picker is showing */\n'
               'var askLast = null;         /* the last question, re-run on every render */\n\n'
               'function readHash(){')

    html = sub('  var pid = parseInt(q.get("player"), 10);\n  if (byId[pid]) state.player = pid;',
               '  var pid = parseInt(q.get("player"), 10);\n  if (byId[pid]) state.player = pid;\n'
               '  var cpid = parseInt(q.get("cmp"), 10);\n'
               '  if (byId[cpid] && cpid !== state.player){ state.compare = cpid; cmpOpen = true; }')
    html = sub('  if (state.mode === "player") q.set("player", state.player);',
               '  if (state.mode === "player") q.set("player", state.player);\n'
               '  if (state.mode === "player" && state.compare) q.set("cmp", state.compare);')

    html = sub('  teamsCache = null;\n  if (!byId[state.player]) state.player = RANKED[0].i;',
               '  teamsCache = null;\n  dataGw = w.gw;\n'
               '  if (!byId[state.player]) state.player = RANKED[0].i;\n'
               '  if (state.compare && !byId[state.compare]) state.compare = null;')

    html = sub('  var pn = document.getElementById("projnote");',
               '  if (state.mode === "ask"){\n'
               '    kicker = "Gameweek " + dataGw + " questions";\n'
               '    headline = aiMode ? "Ask the model: answers come from Gemini, from a slice of this card’s data" : "Ask the card: every answer is read from the numbers on this page, never guessed";\n'
               '  }\n'
               '  var pn = document.getElementById("projnote");')

    html = sub('  else main.innerHTML = renderPicks();',
               '  else if (state.mode === "ask") main.innerHTML = renderAsk();\n'
               '  else main.innerHTML = renderPicks();')
    html = sub('function wire(){\n  if (state.mode === "player") wireSearch();',
               'function wire(){\n  if (state.mode === "player"){ wireSearch(); wireCompare(); }\n'
               '  if (state.mode === "ask") wireAsk();')

    html = sub("  '</div>' +\n  waveStrip(p) +", "  '</div>' +\n  cmpPanel(p) +\n  waveStrip(p) +")

    html = sub("(typeof p.df === \"number\" ? '<span class=\"chip dfx ' + dcls(p.df) + '\">difficulty ' "
               "+ p.df + '/5</span>' : '') +",
               "(typeof p.df === \"number\" ? '<span class=\"chip dfx ' + dcls(p.df) + '\">difficulty ' "
               "+ p.df + '/5</span>' : '') +\n    cmpBtnHTML(p) +")

    html = html.replace('</style>', ASK_CSS + '</style>', 1)
    anchor = 'function matchCardUpcoming(m){'
    html = sub(anchor, ASK_JS.replace('__ASK_AVATAR__', ASK_AVATAR) + '\n' + anchor)
    return html



# ------------------------------------------------------------------ completed seasons
# bootstrap-static no longer carries history_past for this season, so each player's completed
# seasons come from element-summary/{id}.  They are cached, because they change once a season and
# 686 calls are not something a weekly rebuild should repeat.
HIST_CACHE_CANDIDATES = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'history_cache.json'),
                         '/workspace/fpl17/history_cache.json']


def history_map(cache):
    """{player_id: [[season start year, points, minutes, goals, assists, starts, start cost, end cost]]}"""
    out = {}
    for pid, rows in cache.items():
        packed = []
        for r in sorted(rows, key=lambda x: x.get('season_name') or ''):
            try:
                sy = int(str(r.get('season_name')).split('/')[0])
            except (TypeError, ValueError):
                continue
            packed.append([sy, int(r.get('total_points') or 0), int(r.get('minutes') or 0),
                           int(r.get('goals_scored') or 0), int(r.get('assists') or 0),
                           int(r.get('starts') or 0), int(r.get('start_cost') or 0),
                           int(r.get('end_cost') or 0)])
        if packed:
            out[str(pid)] = packed
    return out


def load_history(bs, offline=False, refresh=False):
    """Read the cached completed seasons, fetching the ones still missing."""
    import json as _json
    from concurrent.futures import ThreadPoolExecutor

    cache, path = {}, None
    if not refresh:
        for cand in HIST_CACHE_CANDIDATES:
            if os.path.exists(cand):
                try:
                    cache = _json.load(open(cand))
                    path = cand
                    break
                except Exception:                                   # noqa: BLE001
                    cache = {}
    if path is None:
        path = HIST_CACHE_CANDIDATES[0]

    ids = [el['id'] for el in bs['elements']]
    missing = [i for i in ids if str(i) not in cache]
    if missing and not offline:
        print('history: fetching %d player summaries' % len(missing))

        def one(pid):
            for attempt in range(3):
                try:
                    req = urllib.request.Request(
                        'https://fantasy.premierleague.com/api/element-summary/%d/' % pid,
                        headers={'User-Agent': 'Mozilla/5.0 (fpl-project personal use)'})
                    with urllib.request.urlopen(req, timeout=20) as r:
                        return pid, (_json.loads(r.read().decode()).get('history_past') or [])
                except Exception:                               # noqa: BLE001
                    time.sleep(1.0 * (attempt + 1))
            return pid, None

        failed = 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            for pid, rows in ex.map(one, missing):
                if rows is None:
                    failed += 1
                else:
                    cache[str(pid)] = rows
        if failed:
            print('history: %d player summaries failed; those players carry no history' % failed)
        try:
            _json.dump(cache, open(path, 'w'))
        except Exception:                                       # noqa: BLE001
            pass
    hist = history_map(cache)
    print('history: %d of %d players carry completed seasons' % (len(hist), len(ids)))
    return hist


# ---------------------------------------------------------------- fixture tilt
# The model already carries the opponent through clean sheets and goals conceded. For the
# attacking terms the backtest over GW4-16 says the effect is real but small, so it enters at
# half strength: m = (the side's expected goals that week / the league's) clipped to 0.75-1.35,
# applied to the goals and assists points of forwards and midfielders only.
TILT_GAMMA = 0.5
TILT_LO, TILT_HI = 0.75, 1.35
TILT_POS = ('FWD', 'MID')


def fixture_tilt(players):
    """Tilt forwards' and midfielders' goals and assists by the fixture. Returns players touched."""
    lam = {}
    for p in players:
        v = p.get('lam')
        if v:
            lam.setdefault(p.get('t'), float(v))
    if len(lam) < 10:
        return 0
    mu = sum(lam.values()) / len(lam)
    if mu <= 0:
        return 0
    n = 0
    for p in players:
        if p.get('p') not in TILT_POS:
            continue
        epb = p.get('epb')
        if not p.get('lam') or not epb or len(epb) < 5:
            continue
        m = min(max(float(p['lam']) / mu, TILT_LO), TILT_HI) ** TILT_GAMMA
        offs = p.get('epbon', p['ep']) - p['ep']
        epb = list(epb)
        epb[1] = round(epb[1] * m, 3)
        epb[2] = round(epb[2] * m, 3)
        p['epb'] = epb
        p['ep'] = round(sum(epb), 3)
        p['epbon'] = round(p['ep'] + offs, 3)
        n += 1
    return n


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--offline', action='store_true')
    ap.add_argument('--template', default=TEMPLATE)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    t0 = time.time()

    bs, src = fetch_bootstrap(a.offline)
    fixtures = fetch_fixtures(a.offline)
    t1 = time.time()
    html = open(a.template, encoding='utf-8').read()
    s = html.index('id="payload">') + len('id="payload">')
    e = html.index('</script>', s)
    payload = json.loads(html[s:e])
    gw = payload['meta']['gw']
    payload = rebuild_payload(payload, bs, gw, src, fixtures)

    tilted = fixture_tilt(payload['players'])
    print('fixture tilt: %d forwards and midfielders moved' % tilted)
    dream = dream_team(payload['players'], offline=a.offline)
    codes = {e['id']: e['code'] for e in bs['elements']}
    shots = 0
    for row in dream['xi'] + dream['bench']:
        row['img'] = photo_uri(codes[row['i']], offline=a.offline)
        shots += 1 if row['img'] else 0
    dream.update(gw=gw, cached=(src == 'cache'))
    payload['meta']['dream'] = dream

    # kickoff times: the shipped payload stored the UTC clock as if it were local, two hours early
    # for Cairo. Keep the real instant and let the page format it in Africa/Cairo.
    fx_time = {f['id']: f['kickoff_time'] for f in fixtures}
    fixed = 0
    for m in payload['matches']:
        iso = fx_time.get(m['fixture_id'])
        if iso and m.get('kickoff_utc') != iso:
            m['kickoff_utc'] = iso
            fixed += 1
    if fixed:
        print('kickoff times corrected on %d of %d matches' % (fixed, len(payload['matches'])))

    photos = {}
    for el in bs['elements']:
        fp = os.path.join(PHOTO_DIR, 't%d.webp' % el['id'])
        if os.path.exists(fp):
            photos[str(el['id'])] = ('data:image/webp;base64,' +
                                     base64.b64encode(open(fp, 'rb').read()).decode('ascii'))
    payload['meta']['photos'] = photos
    print('faces: %d of %d players' % (len(photos), len(bs['elements'])))

    payload['future_weeks'] = future_weeks(payload, bs, fixtures, codes, offline=a.offline)
    payload['history_past'] = load_history(bs, offline=a.offline)

    stamp_txt = payload['meta']['team_news']['pulled_local']
    html = patch(html[:s] + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + html[e:], stamp_txt)
    html = add_ask_tab(html)
    t2 = time.time()
    open(a.out, 'w', encoding='utf-8').write(html)
    t3 = time.time()

    n = sum(len(v) for v in payload['meta']['team_news']['teams'].values())
    print('source: %s | players flagged: %d across %d teams | pulled %s | deadline %s'
          % (src, n, len(payload['meta']['team_news']['teams']),
             payload['meta']['team_news']['pulled_local'], payload['meta']['team_news']['deadline_local']))
    print('dream team: %s | xPts %.2f, with captain %.2f | photos %d of 15'
          % (dream['formation'], dream['xp11'], dream['xp_cap'], shots))
    print('wrote %s (%.0f KB)' % (a.out, os.path.getsize(a.out) / 1024))
    print('timing: fetch %.1fs | rebuild+patch %.2fs | write %.2fs | total %.1fs'
          % (t1 - t0, t2 - t1, t3 - t2, t3 - t0))


if __name__ == '__main__':
    main()
