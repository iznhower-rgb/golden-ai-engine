import os, json, math, difflib, unicodedata, warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta

import requests
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings('ignore')

ODDS_API_KEY = os.environ.get('ODDS_API_KEY', '').strip()
PITCH_API_KEY = os.environ.get('PITCH_API_KEY', '').strip()
PITCH_HEADERS = {'X-API-KEY': PITCH_API_KEY, 'User-Agent': 'Mozilla/5.0 (Linux; Android 14)'}

SEASONS = ['2324', '2425', '2526', '2627']
LEAGUES = {
    'E0':  ('Premier League',       'soccer_epl',                    'eng.1', 'l_4WFCIZ'),
    'E1':  ('Championship',         'soccer_efl_champ',              'eng.2', 'l_4DWyTT'),
    'SP1': ('La Liga',              'soccer_spain_la_liga',          'esp.1', 'l_0ErfuF'),
    'D1':  ('Bundesliga',           'soccer_germany_bundesliga',     'ger.1', 'l_1Isor4'),
    'I1':  ('Serie A',              'soccer_italy_serie_a',          'ita.1', 'l_0ALvwF'),
    'F1':  ('Ligue 1',              'soccer_france_ligue_one',       'fra.1', 'l_3FJFUl'),
    'N1':  ('Eredivisie',           'soccer_netherlands_eredivisie', 'ned.1', 'l_4H43wr'),
    'P1':  ('Liga Portugal',        'soccer_portugal_primeira_liga', 'por.1', 'l_4QexZg'),
    'B1':  ('Belgian Pro League',   'soccer_belgium_first_div',      'bel.1', None),
    'T1':  ('Turkish Super Lig',    'soccer_turkey_super_league',    'tur.1', 'l_0S1uaf'),
    'SC0': ('Scottish Premiership', 'soccer_spl',                    'sco.1', 'l_1LMdEO'),
    'G1':  ('Greece Super League',  'soccer_greece_super_league',    'gre.1', 'l_3xwVF2'),
}
UEFA_LEAGUES = {'UCL': 'l_0bfbkO', 'UEL': 'l_38d9HA', 'UECL': 'l_2WZ2tt'}
TOP_TOTALS_LEAGUES = {'E0', 'SP1', 'D1', 'I1', 'F1'}

LEAGUE_CENTERS = {
    'E0': (52.5, -1.5), 'E1': (52.6, -1.5), 'SP1': (40.4, -3.7), 'D1': (51.1, 9.8),
    'I1': (43.8, 11.2), 'F1': (47.2, 2.5), 'N1': (52.1, 5.1), 'P1': (39.7, -8.5),
    'B1': (50.8, 4.4), 'T1': (40.5, 29.8), 'SC0': (56.0, -3.8), 'G1': (38.5, 23.4)
}
TEAM_COORDS = {
    'arsenal': (51.55, -0.11), 'chelsea': (51.48, -0.19), 'tottenham hotspur': (51.60, -0.06),
    'west ham united': (51.54, -0.02), 'crystal palace': (51.40, -0.09), 'fulham': (51.47, -0.22),
    'brentford': (51.49, -0.29), 'liverpool': (53.43, -2.96), 'everton': (53.44, -2.97),
    'manchester city': (53.48, -2.20), 'manchester united': (53.46, -2.29), 'newcastle united': (54.98, -1.62),
    'aston villa': (52.51, -1.88), 'brighton and hove albion': (50.86, -0.08), 'bournemouth': (50.74, -1.84),
    'nottingham forest': (52.94, -1.13), 'wolverhampton wanderers': (52.59, -2.13), 'leicester city': (52.62, -1.14),
    'real madrid': (40.45, -3.69), 'atletico madrid': (40.44, -3.60), 'barcelona': (41.38, 2.12),
    'espanyol': (41.35, 2.08), 'sevilla': (37.38, -5.97), 'real betis': (37.36, -5.98),
    'athletic bilbao': (43.26, -2.95), 'real sociedad': (43.30, -1.97), 'valencia': (39.47, -0.36),
    'villarreal': (39.94, -0.10), 'celta vigo': (42.21, -8.74), 'rayo vallecano': (40.39, -3.66),
    'bayern munich': (48.22, 11.62), 'borussia dortmund': (51.49, 7.45), 'bayer leverkusen': (51.04, 7.00),
    'rb leipzig': (51.35, 12.35), 'eintracht frankfurt': (50.07, 8.65), 'stuttgart': (48.79, 9.23),
    'inter milan': (45.48, 9.12), 'ac milan': (45.48, 9.12), 'juventus': (45.11, 7.64),
    'napoli': (40.83, 14.19), 'roma': (41.93, 12.45), 'lazio': (41.93, 12.45), 'atalanta': (45.71, 9.68),
    'paris saint germain': (48.84, 2.25), 'marseille': (43.27, 5.40), 'lyon': (45.77, 4.98),
    'monaco': (43.73, 7.42), 'lille': (50.61, 3.13), 'nice': (43.71, 7.19),
    'ajax': (52.31, 4.94), 'psv': (51.44, 5.47), 'feyenoord': (51.89, 4.52),
    'porto': (41.16, -8.58), 'benfica': (38.75, -9.18), 'sporting lisbon': (38.76, -9.16),
    'galatasaray': (41.10, 28.99), 'fenerbahce': (40.99, 29.04), 'besiktas': (41.04, 28.99),
    'celtic': (55.85, -4.21), 'rangers': (55.85, -4.31), 'olympiacos': (37.95, 23.66), 'paok salonika': (40.61, 22.97)
}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin(math.radians(lat2 - lat1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return round(2 * R * math.asin(math.sqrt(a)))

def get_coords(team_name, lc):
    return TEAM_COORDS.get(clean_str(team_name), LEAGUE_CENTERS.get(lc, (48.0, 4.0)))

def get_travel_km(home_name, away_name, lc):
    ch, ca = get_coords(home_name, lc), get_coords(away_name, lc)
    return 220 if ch == ca else max(15, haversine_km(ca[0], ca[1], ch[0], ch[1]))

weather_mem = {}
def fetch_match_weather(home_name, lc, kickoff_iso):
    lat, lon = get_coords(home_name, lc)
    key = (round(lat, 1), round(lon, 1))
    if key not in weather_mem:
        try:
            r = requests.get("https://api.open-meteo.com/v1/forecast", params={
                'latitude': lat, 'longitude': lon, 'hourly': 'precipitation,wind_speed_10m',
                'forecast_days': 6, 'timezone': 'UTC'
            }, timeout=8)
            weather_mem[key] = r.json().get('hourly', {}) if r.status_code == 200 else {}
        except Exception:
            weather_mem[key] = {}
    hr_data = weather_mem.get(key, {})
    times = hr_data.get('time', [])
    target_hr = kickoff_iso[:13] + ":00"
    if target_hr in times:
        idx = times.index(target_hr)
        prec = float((hr_data.get('precipitation') or [0.0])[idx] or 0.0)
        wind = float((hr_data.get('wind_speed_10m') or [10.0])[idx] or 10.0)
        return round(prec, 1), round(wind, 1)
    return 0.0, 10.0

TEAM_ALIAS = {
    'man united': 'manchester united', 'man utd': 'manchester united', 'man city': 'manchester city',
    'nott m forest': 'nottingham forest', 'nottingham': 'nottingham forest', 'wolves': 'wolverhampton wanderers',
    'spurs': 'tottenham hotspur', 'tottenham': 'tottenham hotspur', 'newcastle': 'newcastle united',
    'west ham': 'west ham united', 'brighton': 'brighton and hove albion', 'leicester': 'leicester city',
    'ipswich': 'ipswich town', 'sheff united': 'sheffield united', 'sheff wed': 'sheffield wednesday',
    'ath madrid': 'atletico madrid', 'ath bilbao': 'athletic bilbao', 'athletic club': 'athletic bilbao',
    'betis': 'real betis', 'sociedad': 'real sociedad', 'celta': 'celta vigo', 'espanol': 'espanyol', 'vallecano': 'rayo vallecano',
    'bayern munich': 'bayern munich', 'bayern munchen': 'bayern munich', 'dortmund': 'borussia dortmund',
    'leverkusen': 'bayer leverkusen', 'm gladbach': 'borussia monchengladbach', 'ein frankfurt': 'eintracht frankfurt',
    'inter': 'inter milan', 'internazionale': 'inter milan', 'milan': 'ac milan',
    'paris sg': 'paris saint germain', 'psg': 'paris saint germain', 'st etienne': 'saint etienne',
    'az alkmaar': 'az', 'psv eindhoven': 'psv', 'fc porto': 'porto', 'sporting cp': 'sporting lisbon', 'sp lisbon': 'sporting lisbon',
    'club brugge': 'brugge', 'standard': 'standard liege', 'olympiakos': 'olympiacos', 'paok': 'paok salonika', 'aek': 'aek athens',
    'hearts': 'heart of midlothian', 'nijmegen': 'nec nijmegen', 'groningen': 'fc groningen',
    'sparta rotterdam': 'sparta rotterdam', 'motherwell': 'motherwell', 'st mirren': 'st mirren', 'falkirk': 'falkirk', 'dundee': 'dundee fc'
}

def clean_str(s):
    if not isinstance(s, str): return ""
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('ascii').lower().strip().replace('&', ' and ')
    for ch in ['.', '-', "'", '_']: s = s.replace(ch, ' ')
    tokens = [w for w in s.split() if w not in {'fc', 'cf', 'sc', 'ac', 'afc', 'ssc', 'sv', 'vfb', '1', '04', '05'}]
    return TEAM_ALIAS.get(' '.join(tokens), ' '.join(tokens))

def am_to_dec(raw):
    if raw is None: return None
    s = str(raw).strip()
    if not s: return None
    if s.lower() == 'even': return 2.0
    try:
        v = float(s.replace('+', ''))
        if v == 0: return None
        return (1.0 + v / 100.0) if v > 0 else (1.0 + 100.0 / abs(v))
    except Exception: return None

def load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f: return json.load(f)
        except Exception: pass
    return default

def parse_stat_num(val):
    if val is None: return None
    try: return float(str(val).split()[0].replace('%', ''))
    except Exception: return None

def parse_stat_pct(val):
    if val is None: return 50.0
    s = str(val)
    if '(' in s and '%' in s:
        try: return float(s.split('(')[1].split('%')[0])
        except Exception: pass
    return 50.0

def extract_pitch_periods(periods):
    out = {}
    for p in (periods or []):
        pname = p.get('period')
        if pname in ('All', 'FirstHalf', 'SecondHalf'):
            d = {}
            for g in (p.get('groups') or []):
                for it in (g.get('items') or []):
                    if it.get('key'): d[it['key']] = (it.get('home'), it.get('away'))
            out[pname] = d
    return out

def extract_player_details(players_data, home_tid, away_tid):
    hw, aw = {}, {}
    h_best_xg, a_best_xg = (None, 0.0), (None, 0.0)
    h_best_xa, a_best_xa = (None, 0.0), (None, 0.0)
    for entry in (players_data or []):
        tid = entry.get('team_id'); p_info = entry.get('player') or {}; pid = p_info.get('id')
        if not pid: continue
        st_map = {}
        for sec in (entry.get('stats') or []):
            if sec.get('key') == 'top_stats':
                for _, item in (sec.get('stats') or {}).items():
                    k, v = item.get('key'), (item.get('stat') or {}).get('value')
                    if k and v is not None:
                        try: st_map[k] = float(v)
                        except Exception: pass
        mins = st_map.get('minutes_played', 0.0)
        if mins < 10: continue
        xg, xa, da, rat = st_map.get('expected_goals', 0.0), st_map.get('expected_assists', 0.0), st_map.get('defensive_actions', 0.0), st_map.get('rating_title', 6.3)
        w = max(0.05, (0.45 * xg + 0.35 * xa + 0.03 * da + 0.10 * max(0.0, rat - 6.0))) * min(1.0, mins / 90.0)
        if tid == home_tid:
            hw[pid] = round(w, 4)
            if xg > h_best_xg[1]: h_best_xg = (pid, xg)
            if xa > h_best_xa[1]: h_best_xa = (pid, xa)
        elif tid == away_tid:
            aw[pid] = round(w, 4)
            if xg > a_best_xg[1]: a_best_xg = (pid, xg)
            if xa > a_best_xa[1]: a_best_xa = (pid, xa)
    return hw, aw, h_best_xg[0], h_best_xa[0], a_best_xg[0], a_best_xa[0]

print("1. سحب بيانات PitchAPI (xG, PSxG, xT, PPDA, اللاعبين، الثنائيات، والمدربين)...")
pitch_cache = load_json('pitch_stats_cache.json', {'matches': {}, 'team_logos': {}, 'team_player_weights': {}, 'team_duo': {}, 'team_coaches': {}})
pitch_cache.setdefault('team_player_weights', {}); pitch_cache.setdefault('team_logos', {})
pitch_cache.setdefault('team_duo', {}); pitch_cache.setdefault('team_coaches', {})
uefa_dates, pitch_upcoming = {}, {}

if PITCH_API_KEY:
    if LEAGUES['B1'][3] is None:
        try:
            rl = requests.get("https://api.pitchapi.dev/v1/leagues", headers=PITCH_HEADERS, timeout=15).json()
            for lg in rl.get('data', {}).get('leagues', []):
                if lg.get('country_code') == 'BEL' and 'pro league' in lg.get('name', '').lower() and 'challenger' not in lg.get('name', '').lower():
                    LEAGUES['B1'] = (LEAGUES['B1'][0], LEAGUES['B1'][1], LEAGUES['B1'][2], lg['id']); break
        except Exception: pass

    to_fetch = []
    for lc, (_, _, _, pid) in LEAGUES.items():
        if not pid: continue
        try:
            rm = requests.get(f"https://api.pitchapi.dev/v1/leagues/{pid}/matches", headers=PITCH_HEADERS, params={'season': '2026/2027'}, timeout=15)
            if rm.status_code != 200: continue
            for m in rm.json().get('data', {}).get('matches', []):
                mid = m['id']; hn, an = m['home_team']['name'], m['away_team']['name']
                if m['home_team'].get('image_url'): pitch_cache['team_logos'][clean_str(hn)] = m['home_team']['image_url']
                if m['away_team'].get('image_url'): pitch_cache['team_logos'][clean_str(an)] = m['away_team']['image_url']
                cached_m = pitch_cache['matches'].get(mid)
                if m.get('status') == 'finished' and (not cached_m or 'xg_2h_ratio_h' not in cached_m):
                    to_fetch.append((lc, m))
                elif m.get('status') not in ('finished', 'canceled'):
                    pitch_upcoming[(lc, clean_str(hn), clean_str(an))] = m
        except Exception: pass

    for _, u_id in UEFA_LEAGUES.items():
        try:
            ru = requests.get(f"https://api.pitchapi.dev/v1/leagues/{u_id}/matches", headers=PITCH_HEADERS, params={'season': '2026/2027'}, timeout=15)
            if ru.status_code != 200: continue
            for m in ru.json().get('data', {}).get('matches', []):
                if m.get('date'):
                    for side in ('home_team', 'away_team'): uefa_dates.setdefault(clean_str(m[side]['name']), []).append(m['date'])
        except Exception: pass

    def fetch_single_pitch_match(item):
        lc, m = item; mid = m['id']
        r_det = requests.get(f"https://api.pitchapi.dev/v1/matches/{mid}", headers=PITCH_HEADERS, timeout=12).json().get('data', {})
        r_st = requests.get(f"https://api.pitchapi.dev/v1/matches/{mid}/stats", headers=PITCH_HEADERS, timeout=12).json().get('data', {})
        r_pl = requests.get(f"https://api.pitchapi.dev/v1/matches/{mid}/players", headers=PITCH_HEADERS, timeout=12).json().get('data', [])
        r_lu = requests.get(f"https://api.pitchapi.dev/v1/matches/{mid}/lineups", headers=PITCH_HEADERS, timeout=12).json().get('data', {})
        per = extract_pitch_periods(r_st.get('periods', [])); sa = per.get('All', {})
        def get_pair(key, d_val=0.0):
            raw = sa.get(key, (None, None))
            return (parse_stat_num(raw[0]) if parse_stat_num(raw[0]) is not None else d_val), (parse_stat_num(raw[1]) if parse_stat_num(raw[1]) is not None else d_val)
        xg, xgot, xg_set = get_pair('expected_goals', None), get_pair('expected_goals_on_target', None), get_pair('expected_goals_set_play', 0.25)
        box, big, sib = get_pair('touches_opp_box', 15.0), get_pair('big_chance', 1.0), get_pair('shots_inside_box', 5.0)
        ohp, ownp, pas = get_pair('opposition_half_passes', 150.0), get_pair('own_half_passes', 180.0), get_pair('passes', 380.0)
        tck, itc, fls, yc = get_pair('matchstats.headers.tackles', 12.0), get_pair('interceptions', 9.0), get_pair('fouls', 11.0), get_pair('yellow_cards', 2.0)
        aer_raw = sa.get('aerials_won', (None, None)); aer_h, aer_a = parse_stat_pct(aer_raw[0]), parse_stat_pct(aer_raw[1])
        s1, s2 = per.get('FirstHalf', {}), per.get('SecondHalf', {})
        xg1_h, xg1_a = parse_stat_num((s1.get('expected_goals') or (0.5, 0.5))[0]) or 0.5, parse_stat_num((s1.get('expected_goals') or (0.5, 0.5))[1]) or 0.5
        xg2_h, xg2_a = parse_stat_num((s2.get('expected_goals') or (0.5, 0.5))[0]) or 0.5, parse_stat_num((s2.get('expected_goals') or (0.5, 0.5))[1]) or 0.5
        hw_m, aw_m, h_fin, h_cre, a_fin, a_cre = extract_player_details(r_pl, m['home_team']['id'], m['away_team']['id'])
        ch_name = ((r_lu.get('home') or {}).get('coach') or {}).get('name')
        ca_name = ((r_lu.get('away') or {}).get('coach') or {}).get('name')
        return mid, {
            'lc': lc, 'date': m['date'], 'h': clean_str(m['home_team']['name']), 'a': clean_str(m['away_team']['name']),
            'sh': m.get('score_home'), 'sa': m.get('score_away'), 'xg_h': xg[0], 'xg_a': xg[1], 'xgot_h': xgot[0], 'xgot_a': xgot[1],
            'xt_h': round(0.04 * box[0] + 0.35 * big[0] + 0.08 * sib[0] + 0.003 * ohp[0], 3),
            'xt_a': round(0.04 * box[1] + 0.35 * big[1] + 0.08 * sib[1] + 0.003 * ohp[1], 3),
            'ppda_h': round(pas[1] / max(1.0, tck[0] + itc[0] + fls[0]), 2), 'ppda_a': round(pas[0] / max(1.0, tck[1] + itc[1] + fls[1]), 2),
            'set_share_h': round(xg_set[0] / max(0.3, (xg[0] or 1.2)), 3), 'set_share_a': round(xg_set[1] / max(0.3, (xg[1] or 1.0)), 3),
            'aer_h': aer_h, 'aer_a': aer_a, 'own_pass_h': round(ownp[0] / max(50.0, pas[0]), 3), 'own_pass_a': round(ownp[1] / max(50.0, pas[1]), 3),
            'xg_2h_ratio_h': round(xg2_h / max(0.2, xg1_h + xg2_h), 3), 'xg_2h_ratio_a': round(xg2_a / max(0.2, xg1_a + xg2_a), 3),
            'ref': r_det.get('referee'), 'cards_tot': yc[0] + yc[1],
            'hw': hw_m, 'aw': aw_m, 'duo_h': (h_fin, h_cre), 'duo_a': (a_fin, a_cre), 'ch_coach': ch_name, 'ca_coach': ca_name
        }

    to_fetch.sort(key=lambda x: x[1].get('date', ''), reverse=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for fut in as_completed([pool.submit(fetch_single_pitch_match, it) for it in to_fetch[:70]]):
            try:
                mid, rec = fut.result()
                hw_m, aw_m = rec.pop('hw', {}), rec.pop('aw', {})
                duo_h, duo_a = rec.pop('duo_h', (None, None)), rec.pop('duo_a', (None, None))
                ch_c, ca_c = rec.pop('ch_coach', None), rec.pop('ca_coach', None)
                pitch_cache['matches'][mid] = rec
                for t_key, wmap in [(rec['h'], hw_m), (rec['a'], aw_m)]:
                    if wmap:
                        store = pitch_cache['team_player_weights'].setdefault(t_key, {})
                        for pid, val in wmap.items(): store[pid] = round(0.75 * store[pid] + 0.25 * val, 4) if pid in store else val
                for t_key, (fin_id, cre_id) in [(rec['h'], duo_h), (rec['a'], duo_a)]:
                    if fin_id or cre_id:
                        d_st = pitch_cache['team_duo'].setdefault(t_key, {})
                        if fin_id: d_st['fin'] = fin_id
                        if cre_id: d_st['cre'] = cre_id
                for t_key, cname in [(rec['h'], ch_c), (rec['a'], ca_c)]:
                    if cname:
                        c_st = pitch_cache['team_coaches'].get(t_key)
                        if not c_st: pitch_cache['team_coaches'][t_key] = {'coach': cname, 'games': 6, 'changed': False}
                        elif c_st.get('coach') != cname: pitch_cache['team_coaches'][t_key] = {'coach': cname, 'games': 1, 'changed': True}
                        else:
                            c_st['games'] = c_st.get('games', 6) + 1
                            if c_st['games'] > 4: c_st['changed'] = False
            except Exception: pass

def dixon_coles_probs(exp_h, exp_a, rho=-0.08, max_g=7):
    exp_h, exp_a = float(np.clip(exp_h, 0.2, 4.5)), float(np.clip(exp_a, 0.2, 4.5))
    m = np.outer([poisson.pmf(i, exp_h) for i in range(max_g)], [poisson.pmf(j, exp_a) for j in range(max_g)])
    m[0, 0] *= max(1e-4, 1 - exp_h * exp_a * rho); m[0, 1] *= max(1e-4, 1 + exp_h * rho)
    m[1, 0] *= max(1e-4, 1 + exp_a * rho); m[1, 1] *= max(1e-4, 1 - rho); m /= m.sum()
    p_h, p_d, p_a = float(np.sum(np.tril(m, -1))), float(np.sum(np.diag(m))), float(np.sum(np.triu(m, 1)))
    p_o25 = float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i + j >= 3))
    p_btts = float(sum(m[i, j] for i in range(1, max_g) for j in range(1, max_g)))
    return p_h, p_d, p_a, p_o25, 1.0 - p_o25, p_btts, m

def pick_consistent_score(m, market_code, no_bet):
    if no_bet:
        sc = np.unravel_index(np.argmax(m), m.shape)
        return f"{sc[0]} - {sc[1]}"
    best_ij, best_v = (1, 1), -1.0
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ok = (
                (market_code == '1' and i > j) or
                (market_code == 'X' and i == j) or
                (market_code == '2' and i < j) or
                (market_code == 'Over 2.5' and i + j >= 3) or
                (market_code == 'Under 2.5' and i + j <= 2) or
                (market_code == 'BTTS' and i >= 1 and j >= 1)
            )
            if ok and m[i, j] > best_v:
                best_v = m[i, j]; best_ij = (i, j)
    if best_v < 0:
        best_ij = np.unravel_index(np.argmax(m), m.shape)
    return f"{best_ij[0]} - {best_ij[1]}" 

def extract_sharp_probs(row):
    for cols in [('PSH', 'PSD', 'PSA'), ('AvgH', 'AvgD', 'AvgA'), ('B365H', 'B365D', 'B365A')]:
        h, d, a = row.get(cols[0]), row.get(cols[1]), row.get(cols[2])
        if pd.notna(h) and pd.notna(d) and pd.notna(a) and h > 1.0 and d > 1.0 and a > 1.0:
            inv = np.array([1/h, 1/d, 1/a]); p = inv / inv.sum(); return float(p[0]), float(p[1]), float(p[2])
    return np.nan, np.nan, np.nan

def extract_over25_prob(row):
    for cols in [('P>2.5', 'P<2.5'), ('B365>2.5', 'B365<2.5')]:
        o, u = row.get(cols[0]), row.get(cols[1])
        if pd.notna(o) and pd.notna(u) and o > 1.0 and u > 1.0:
            inv = np.array([1/o, 1/u]); return float((inv / inv.sum())[0])
    return np.nan

frames = []
cols_keep = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST', 'HC', 'AC',
             'HY', 'AY', 'HR', 'AR', 'Referee', 'B365H', 'B365D', 'B365A', 'PSH', 'PSD', 'PSA',
             'AvgH', 'AvgD', 'AvgA', 'B365>2.5', 'B365<2.5', 'P>2.5', 'P<2.5']
for s in SEASONS:
    for lc in LEAGUES:
        try:
            d = pd.read_csv(f"https://www.football-data.co.uk/mmz4281/{s}/{lc}.csv", encoding='latin1')
            d = d.dropna(subset=['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])
            d = d[[c for c in cols_keep if c in d.columns]].copy()
            d['LeagueCode'], d['Season'] = lc, s
            d['Date'] = pd.to_datetime(d['Date'], dayfirst=True, format='mixed', errors='coerce')
            frames.append(d.dropna(subset=['Date']))
        except Exception: pass

raw_df = pd.concat(frames, ignore_index=True).sort_values('Date').reset_index(drop=True)
pitch_lookup = {(r['lc'], r['date'], r['h'], r['a']): r for r in pitch_cache['matches'].values()}
league_avg, teams, ref_stats, league_teams = {}, {}, {}, {lc: set() for lc in LEAGUES}

def get_team(name, season):
    if name not in teams:
        teams[name] = {
            'elo': 1500.0, 'att_h': 1.0, 'def_h': 1.0, 'att_a': 1.0, 'def_a': 1.0,
            'xg_for_ema': 1.35, 'xg_ag_ema': 1.35, 'xgot_for_ema': 1.20, 'xt_for_ema': 1.50, 'ppda_ema': 11.5,
            'set_share_ema': 0.24, 'aer_pct_ema': 50.0, 'own_pass_ema': 0.48, 'xg_2h_ema': 0.54, 'luck_ema': 0.0,
            'g_for_ema': 1.35, 'g_ag_ema': 1.35, 'sot_ema': 4.5, 'corners_ema': 5.0, 'cards_ema': 2.0, 'opp_adj_ema': 0.0,
            'last5_pts': deque(maxlen=5), 'dates': deque(maxlen=15),
            'last_season': season, 'season_pts': 0, 'season_games': 0, 'total_games': 0
        }
    t = teams[name]
    if t['last_season'] != season:
        t['elo'] = 0.75 * t['elo'] + 0.25 * 1500.0
        for k in ['att_h', 'def_h', 'att_a', 'def_a']: t[k] = 0.75 * t[k] + 0.25 * 1.0
        t['last_season'], t['season_pts'], t['season_games'] = season, 0, 0
    return t

def played_uefa_recently(team_clean, ref_date_str):
    ref_d = pd.to_datetime(ref_date_str)
    for ds in uefa_dates.get(team_clean, []):
        if 1 <= (ref_d - pd.to_datetime(ds)).days <= 7: return 1
    return 0

alpha_ema, lr_strength, feature_rows = 0.22, 0.08, []
LEAGUE_IDS = {c: i for i, c in enumerate(sorted(LEAGUES.keys()))}

for _, row in raw_df.iterrows():
    lc, season, date = row['LeagueCode'], row['Season'], row['Date']
    h_name, a_name = row['HomeTeam'], row['AwayTeam']
    ch, ca = clean_str(h_name), clean_str(a_name)
    league_teams[lc].add(h_name); league_teams[lc].add(a_name)
    if lc not in league_avg: league_avg[lc] = [1.50, 1.20]
    lg_h, lg_a = league_avg[lc]
    ht, at = get_team(h_name, season), get_team(a_name, season)

    p_rec = None
    for dlt in [0, -1, 1]:
        d_str = (date + pd.Timedelta(days=dlt)).strftime('%Y-%m-%d')
        if (lc, d_str, ch, ca) in pitch_lookup: p_rec = pitch_lookup[(lc, d_str, ch, ca)]; break

    ref_name = (p_rec['ref'] if p_rec and p_rec.get('ref') else None) or (str(row['Referee']) if pd.notna(row.get('Referee')) else None)
    ref_avg_cards = ref_stats[ref_name]['avg'] if (ref_name and ref_name in ref_stats) else 3.8
    travel_km = get_travel_km(h_name, a_name, lc)
    u_h, u_a = played_uefa_recently(ch, date.strftime('%Y-%m-%d')), played_uefa_recently(ca, date.strftime('%Y-%m-%d'))

    h_rest = min(14, (date - ht['dates'][-1]).days) if ht['dates'] else 7
    a_rest = min(14, (date - at['dates'][-1]).days) if at['dates'] else 7
    h_14d = sum(1 for d in ht['dates'] if (date - d).days <= 14)
    a_14d = sum(1 for d in at['dates'] if (date - d).days <= 14)
    h_ppg5, a_ppg5 = (float(np.mean(ht['last5_pts'])) if ht['last5_pts'] else 1.35), (float(np.mean(at['last5_pts'])) if at['last5_pts'] else 1.35)
    h_sppg, a_sppg = (ht['season_pts'] / ht['season_games'] if ht['season_games'] > 0 else 1.35), (at['season_pts'] / at['season_games'] if at['season_games'] > 0 else 1.35)

    exp_h, exp_a = ht['att_h'] * at['def_a'] * lg_h, at['att_a'] * ht['def_h'] * lg_a
    p_h, p_d, p_a, p_o25, p_u25, p_btts, _ = dixon_coles_probs(exp_h, exp_a)
    mkt_h, mkt_d, mkt_a = extract_sharp_probs(row)
    mkt_o25 = extract_over25_prob(row)
    hg, ag = int(row['FTHG']), int(row['FTAG'])

    clash_set_h = ht['set_share_ema'] * (100.0 - at['aer_pct_ema']); clash_set_a = at['set_share_ema'] * (100.0 - ht['aer_pct_ema'])
    clash_press_h = max(0.0, 15.0 - ht['ppda_ema']) * at['own_pass_ema']; clash_press_a = max(0.0, 15.0 - at['ppda_ema']) * ht['own_pass_ema']

    feature_rows.append({
        'league_id': LEAGUE_IDS[lc], 'h_games': ht['total_games'], 'a_games': at['total_games'],
        'elo_h': ht['elo'], 'elo_a': at['elo'], 'elo_diff': ht['elo'] - at['elo'],
        'att_h': ht['att_h'], 'def_h': ht['def_h'], 'att_a': ht['att_a'], 'def_a': ht['def_a'],
        'matchup_h': ht['att_h'] * at['def_a'], 'matchup_a': at['att_a'] * ht['def_h'],
        'h_xg_ema': ht['xg_for_ema'], 'h_xga_ema': ht['xg_ag_ema'], 'a_xg_ema': at['xg_for_ema'], 'a_xga_ema': at['xg_ag_ema'],
        'h_xgot_ema': ht['xgot_for_ema'], 'a_xgot_ema': at['xgot_for_ema'], 'h_xt_ema': ht['xt_for_ema'], 'a_xt_ema': at['xt_for_ema'],
        'h_ppda_ema': ht['ppda_ema'], 'a_ppda_ema': at['ppda_ema'],
        'h_set_share': ht['set_share_ema'], 'a_set_share': at['set_share_ema'], 'h_aer': ht['aer_pct_ema'], 'a_aer': at['aer_pct_ema'],
        'clash_set_h': clash_set_h, 'clash_set_a': clash_set_a, 'clash_press_h': clash_press_h, 'clash_press_a': clash_press_a,
        'h_2h_ratio': ht['xg_2h_ema'], 'a_2h_ratio': at['xg_2h_ema'], 'h_luck': ht['luck_ema'], 'a_luck': at['luck_ema'], 'luck_diff': ht['luck_ema'] - at['luck_ema'], 'h_luck': ht['luck_ema'], 'a_luck': at['luck_ema'], 'luck_diff': ht['luck_ema'] - at['luck_ema'], 'date_ts': date,
        'h_g_ema': ht['g_for_ema'], 'h_ga_ema': ht['g_ag_ema'], 'a_g_ema': at['g_for_ema'], 'a_ga_ema': at['g_ag_ema'],
        'h_sot_ema': ht['sot_ema'], 'a_sot_ema': at['sot_ema'], 'h_corners_ema': ht['corners_ema'], 'a_corners_ema': at['corners_ema'],
        'h_cards_ema': ht['cards_ema'], 'a_cards_ema': at['cards_ema'], 'h_opp_adj': ht['opp_adj_ema'], 'a_opp_adj': at['opp_adj_ema'],
        'h_rest': h_rest, 'a_rest': a_rest, 'rest_diff': h_rest - a_rest, 'h_14d': h_14d, 'a_14d': a_14d,
        'travel_km': travel_km, 'uefa_h': u_h, 'uefa_a': u_a, 'ref_cards': ref_avg_cards,
        'h_ppg5': h_ppg5, 'a_ppg5': a_ppg5, 'h_sppg': h_sppg, 'a_sppg': a_sppg, 'sppg_diff': h_sppg - a_sppg,
        'dc_exp_h': exp_h, 'dc_exp_a': exp_a, 'exp_total_goals': exp_h + exp_a,
        'dc_p_h': p_h, 'dc_p_d': p_d, 'dc_p_a': p_a, 'dc_p_o25': p_o25, 'dc_p_u25': p_u25, 'dc_p_btts': p_btts,
        'mkt_p_h': mkt_h, 'mkt_p_d': mkt_d, 'mkt_p_a': mkt_a, 'mkt_p_o25': mkt_o25,
        'edge_dc_mkt_h': p_h - mkt_h if pd.notna(mkt_h) else np.nan, 'edge_dc_mkt_a': p_a - mkt_a if pd.notna(mkt_a) else np.nan, 'edge_dc_mkt_o25': p_o25 - mkt_o25 if pd.notna(mkt_o25) else np.nan,
        'y_home': 1 if hg > ag else 0, 'y_draw': 1 if hg == ag else 0, 'y_away': 1 if ag > hg else 0,
        'y_o25': 1 if (hg + ag) >= 3 else 0, 'y_u25': 1 if (hg + ag) <= 2 else 0, 'y_btts': 1 if (hg > 0 and ag > 0) else 0,
    })

    h_xg = float(p_rec['xg_h']) if (p_rec and p_rec.get('xg_h') is not None) else (0.25 * (float(row['HST']) if pd.notna(row.get('HST')) else hg * 2.2) + 0.05 * (float(row['HS']) if pd.notna(row.get('HS')) else 11) + 0.03 * (float(row['HC']) if pd.notna(row.get('HC')) else 5))
    a_xg = float(p_rec['xg_a']) if (p_rec and p_rec.get('xg_a') is not None) else (0.25 * (float(row['AST']) if pd.notna(row.get('AST')) else ag * 2.2) + 0.05 * (float(row['AS']) if pd.notna(row.get('AS')) else 9) + 0.03 * (float(row['AC']) if pd.notna(row.get('AC')) else 4))
    h_xgot = float(p_rec['xgot_h']) if (p_rec and p_rec.get('xgot_h') is not None) else h_xg * 0.90
    a_xgot = float(p_rec['xgot_a']) if (p_rec and p_rec.get('xgot_a') is not None) else a_xg * 0.90

    perf_h, perf_a = 0.30 * hg + 0.45 * h_xg + 0.25 * h_xgot, 0.30 * ag + 0.45 * a_xg + 0.25 * a_xgot
    exp_elo_h = 1.0 / (1.0 + 10 ** ((at['elo'] - (ht['elo'] + float(np.clip(45.0 + 65.0 * (lg_h - lg_a), 35.0, 95.0)))) / 400.0))
    blended = 0.55 * (1.0 if hg > ag else (0.5 if hg == ag else 0.0)) + 0.45 * (1.0 / (1.0 + np.exp(-1.2 * (h_xg - a_xg))))
    ht['elo'] += 24.0 * (blended - exp_elo_h); at['elo'] += 24.0 * ((1.0 - blended) - (1.0 - exp_elo_h))
    err_h = np.clip((perf_h - exp_h) / max(exp_h, 0.5), -0.8, 1.5); err_a = np.clip((perf_a - exp_a) / max(exp_a, 0.5), -0.8, 1.5)
    ht['att_h'] = np.clip(ht['att_h'] * (1 + lr_strength * err_h), 0.4, 2.5); at['def_a'] = np.clip(at['def_a'] * (1 + lr_strength * err_h), 0.4, 2.5)
    at['att_a'] = np.clip(at['att_a'] * (1 + lr_strength * err_a), 0.4, 2.5); ht['def_h'] = np.clip(ht['def_h'] * (1 + lr_strength * err_a), 0.4, 2.5)
    league_avg[lc][0] = 0.99 * lg_h + 0.01 * hg; league_avg[lc][1] = 0.99 * lg_a + 0.01 * ag

    ht['xg_for_ema'] = (1 - alpha_ema) * ht['xg_for_ema'] + alpha_ema * h_xg; ht['xg_ag_ema'] = (1 - alpha_ema) * ht['xg_ag_ema'] + alpha_ema * a_xg
    at['xg_for_ema'] = (1 - alpha_ema) * at['xg_for_ema'] + alpha_ema * a_xg; at['xg_ag_ema'] = (1 - alpha_ema) * at['xg_ag_ema'] + alpha_ema * h_xg
    ht['xgot_for_ema'] = (1 - alpha_ema) * ht['xgot_for_ema'] + alpha_ema * h_xgot; at['xgot_for_ema'] = (1 - alpha_ema) * at['xgot_for_ema'] + alpha_ema * a_xgot
    if p_rec:
        ht['xt_for_ema'] = (1 - alpha_ema) * ht['xt_for_ema'] + alpha_ema * p_rec['xt_h']; at['xt_for_ema'] = (1 - alpha_ema) * at['xt_for_ema'] + alpha_ema * p_rec['xt_a']
        ht['ppda_ema'] = (1 - alpha_ema) * ht['ppda_ema'] + alpha_ema * p_rec['ppda_h']; at['ppda_ema'] = (1 - alpha_ema) * at['ppda_ema'] + alpha_ema * p_rec['ppda_a']
        ht['set_share_ema'] = (1 - alpha_ema) * ht['set_share_ema'] + alpha_ema * p_rec.get('set_share_h', 0.24)
        at['set_share_ema'] = (1 - alpha_ema) * at['set_share_ema'] + alpha_ema * p_rec.get('set_share_a', 0.24)
        ht['aer_pct_ema'] = (1 - alpha_ema) * ht['aer_pct_ema'] + alpha_ema * p_rec.get('aer_h', 50.0)
        at['aer_pct_ema'] = (1 - alpha_ema) * at['aer_pct_ema'] + alpha_ema * p_rec.get('aer_a', 50.0)
        ht['own_pass_ema'] = (1 - alpha_ema) * ht['own_pass_ema'] + alpha_ema * p_rec.get('own_pass_h', 0.48)
        at['own_pass_ema'] = (1 - alpha_ema) * at['own_pass_ema'] + alpha_ema * p_rec.get('own_pass_a', 0.48)
        ht['xg_2h_ema'] = (1 - alpha_ema) * ht['xg_2h_ema'] + alpha_ema * p_rec.get('xg_2h_ratio_h', 0.54)
        at['xg_2h_ema'] = (1 - alpha_ema) * at['xg_2h_ema'] + alpha_ema * p_rec.get('xg_2h_ratio_a', 0.54)
    else:
        hst_v = float(row['HST']) if pd.notna(row.get('HST')) else hg * 2.0
        ast_v = float(row['AST']) if pd.notna(row.get('AST')) else ag * 2.0
        hc_v = float(row['HC']) if pd.notna(row.get('HC')) else 5.0
        ac_v = float(row['AC']) if pd.notna(row.get('AC')) else 4.0
        hf_v = float(row['HF']) if pd.notna(row.get('HF')) else 11.0
        af_v = float(row['AF']) if pd.notna(row.get('AF')) else 11.0
        ht['xt_for_ema'] = (1 - alpha_ema) * ht['xt_for_ema'] + alpha_ema * float(np.clip(0.20 * hst_v + 0.06 * hc_v + 0.30, 0.5, 3.2))
        at['xt_for_ema'] = (1 - alpha_ema) * at['xt_for_ema'] + alpha_ema * float(np.clip(0.20 * ast_v + 0.06 * ac_v + 0.30, 0.5, 3.2))
        ht['ppda_ema'] = (1 - alpha_ema) * ht['ppda_ema'] + alpha_ema * float(np.clip(14.5 - 0.25 * hf_v, 6.5, 18.0))
        at['ppda_ema'] = (1 - alpha_ema) * at['ppda_ema'] + alpha_ema * float(np.clip(14.5 - 0.25 * af_v, 6.5, 18.0))
        ht['set_share_ema'] = (1 - alpha_ema) * ht['set_share_ema'] + alpha_ema * float(np.clip(0.14 + 0.02 * hc_v, 0.12, 0.45))
        at['set_share_ema'] = (1 - alpha_ema) * at['set_share_ema'] + alpha_ema * float(np.clip(0.14 + 0.02 * ac_v, 0.12, 0.45))
    ht['luck_ema'] = 0.75 * ht['luck_ema'] + 0.25 * (hg - h_xgot)
    at['luck_ema'] = 0.75 * at['luck_ema'] + 0.25 * (ag - a_xgot)

    ht['g_for_ema'] = (1 - alpha_ema) * ht['g_for_ema'] + alpha_ema * hg; ht['g_ag_ema'] = (1 - alpha_ema) * ht['g_ag_ema'] + alpha_ema * ag
    at['g_for_ema'] = (1 - alpha_ema) * at['g_for_ema'] + alpha_ema * ag; at['g_ag_ema'] = (1 - alpha_ema) * at['g_ag_ema'] + alpha_ema * hg
    ht['opp_adj_ema'] = (1 - alpha_ema) * ht['opp_adj_ema'] + alpha_ema * ((perf_h - exp_h) - (perf_a - exp_a))
    at['opp_adj_ema'] = (1 - alpha_ema) * at['opp_adj_ema'] + alpha_ema * ((perf_a - exp_a) - (perf_h - exp_h))
    if pd.notna(row.get('HST')): ht['sot_ema'] = (1 - alpha_ema) * ht['sot_ema'] + alpha_ema * float(row['HST'])
    if pd.notna(row.get('AST')): at['sot_ema'] = (1 - alpha_ema) * at['sot_ema'] + alpha_ema * float(row['AST'])
    if pd.notna(row.get('HC')): ht['corners_ema'] = (1 - alpha_ema) * ht['corners_ema'] + alpha_ema * float(row['HC'])
    if pd.notna(row.get('AC')): at['corners_ema'] = (1 - alpha_ema) * at['corners_ema'] + alpha_ema * float(row['AC'])
    c_tot = (float(row['HY']) + float(row['AY'])) if (pd.notna(row.get('HY')) and pd.notna(row.get('AY'))) else (p_rec['cards_tot'] if p_rec else 3.8)
    if ref_name:
        rs = ref_stats.setdefault(ref_name, {'n': 0, 'avg': 3.8}); rs['n'] += 1; rs['avg'] = 0.85 * rs['avg'] + 0.15 * c_tot
    hp, ap = (3 if hg > ag else (1 if hg == ag else 0)), (3 if ag > hg else (1 if hg == ag else 0))
    ht['last5_pts'].append(hp); at['last5_pts'].append(ap); ht['season_pts'] += hp; at['season_pts'] += ap
    ht['season_games'] += 1; at['season_games'] += 1; ht['total_games'] += 1; at['total_games'] += 1; ht['dates'].append(date); at['dates'].append(date)

feat_df = pd.DataFrame(feature_rows)
feat_df = feat_df[(feat_df['h_games'] >= 5) & (feat_df['a_games'] >= 5)].reset_index(drop=True)

feature_cols = [
    'league_id', 'elo_h', 'elo_a', 'elo_diff', 'att_h', 'def_h', 'att_a', 'def_a', 'matchup_h', 'matchup_a',
    'h_xg_ema', 'h_xga_ema', 'a_xg_ema', 'a_xga_ema', 'h_xgot_ema', 'a_xgot_ema', 'h_xt_ema', 'a_xt_ema', 'h_ppda_ema', 'a_ppda_ema',
    'h_set_share', 'a_set_share', 'h_aer', 'a_aer', 'clash_set_h', 'clash_set_a', 'clash_press_h', 'clash_press_a', 'h_2h_ratio', 'a_2h_ratio', 'h_luck', 'a_luck', 'luck_diff',
    'h_g_ema', 'h_ga_ema', 'a_g_ema', 'a_ga_ema', 'h_sot_ema', 'a_sot_ema', 'h_corners_ema', 'a_corners_ema',
    'h_cards_ema', 'a_cards_ema', 'h_opp_adj', 'a_opp_adj', 'h_rest', 'a_rest', 'rest_diff', 'h_14d', 'a_14d',
    'travel_km', 'uefa_h', 'uefa_a', 'ref_cards', 'h_ppg5', 'a_ppg5', 'h_sppg', 'a_sppg', 'sppg_diff',
    'dc_exp_h', 'dc_exp_a', 'exp_total_goals', 'dc_p_h', 'dc_p_d', 'dc_p_a', 'dc_p_o25', 'dc_p_u25', 'dc_p_btts',
    'mkt_p_h', 'mkt_p_d', 'mkt_p_a', 'mkt_p_o25', 'edge_dc_mkt_h', 'edge_dc_mkt_a', 'edge_dc_mkt_o25'
]
MARKETS = {
    '1': ('y_home', 'dc_p_h'), 'X': ('y_draw', 'dc_p_d'), '2': ('y_away', 'dc_p_a'),
    'Over 2.5': ('y_o25', 'dc_p_o25'), 'Under 2.5': ('y_u25', 'dc_p_u25'), 'BTTS': ('y_btts', 'dc_p_btts'),
}
split_idx = int(len(feat_df) * 0.85)
tr_df, cal_df = feat_df.iloc[:split_idx], feat_df.iloc[split_idx:]
tr_days = (tr_df['date_ts'].max() - tr_df['date_ts']).dt.days.clip(lower=0)
tr_weights = np.exp(-0.0016 * tr_days).values
models = {}
for m_code, (y_col, dc_col) in MARKETS.items():
    m_xgb = xgb.XGBClassifier(n_estimators=280, max_depth=3, min_child_weight=15, learning_rate=0.025, subsample=0.8, colsample_bytree=0.75, reg_lambda=3.0, eval_metric='logloss', random_state=42, n_jobs=-1).fit(tr_df[feature_cols], tr_df[y_col], sample_weight=tr_weights)
    m_lgb = lgb.LGBMClassifier(n_estimators=280, num_leaves=10, max_depth=3, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.75, reg_lambda=3.0, random_state=42, verbose=-1, n_jobs=-1).fit(tr_df[feature_cols], tr_df[y_col], sample_weight=tr_weights)
    meta = CalibratedClassifierCV(LogisticRegression(C=1.0), method='sigmoid', cv=5).fit(np.column_stack([cal_df[dc_col].values, m_xgb.predict_proba(cal_df[feature_cols])[:, 1], m_lgb.predict_proba(cal_df[feature_cols])[:, 1]]), cal_df[y_col])
    models[m_code] = (m_xgb, m_lgb, meta, dc_col)

def match_team_name(api_name, league_code):
    known = list(league_teams.get(league_code, []))
    if not known: return None
    norm_api, norm_map = clean_str(api_name), {clean_str(k): k for k in known}
    if norm_api in norm_map: return norm_map[norm_api]
    close = difflib.get_close_matches(norm_api, list(norm_map.keys()), n=1, cutoff=0.50)
    return norm_map[close[0]] if close else None

def find_team_logo(team_clean):
    if team_clean in pitch_cache['team_logos']: return pitch_cache['team_logos'][team_clean]
    close = difflib.get_close_matches(team_clean, list(pitch_cache['team_logos'].keys()), n=1, cutoff=0.65)
    return pitch_cache['team_logos'][close[0]] if close else None

def compute_player_and_duo(team_clean, announced_ids):
    if not announced_ids: return 1.0, 100, None
    w_map = pitch_cache.get('team_player_weights', {}).get(team_clean, {})
    factor, pct = 1.0, 100
    if len(w_map) >= 11:
        top11_sum = sum(sorted(w_map.values(), reverse=True)[:11])
        if top11_sum > 0:
            ratio = sum(w_map.get(pid, 0.12) for pid in announced_ids[:11]) / top11_sum
            factor, pct = float(np.clip(0.78 + 0.22 * ratio, 0.78, 1.04)), int(np.clip(round(ratio * 100), 60, 105))
    duo = pitch_cache.get('team_duo', {}).get(team_clean, {})
    fin_id, cre_id = duo.get('fin'), duo.get('cre')
    duo_note = None
    if fin_id and cre_id:
        ann = set(announced_ids)
        if fin_id in ann and cre_id in ann: factor *= 1.03; duo_note = "🔗 الثنائي الهجومي مكتمل"
        elif fin_id not in ann: factor *= 0.94; duo_note = "⚠️ غياب الهداف الأول"
        elif cre_id not in ann: factor *= 0.96; duo_note = "⚠️ غياب صانع الألعاب"
    return float(np.clip(factor, 0.76, 1.06)), pct, duo_note

odds_hist = load_json('odds_history.json', {})
odds_cache = load_json('odds_cache.json', {'last_fetch_utc': None, 'events_by_league': {}})
history_list = load_json('history.json', [])
now_utc = datetime.now(timezone.utc)

espn_finished, espn_upcoming, espn_ah, espn_live_odds, espn_venues = {}, {}, {}, {}, {}
def _fetch_espn_one(lc, slug, d_param):
    params = {'dates': d_param} if d_param else {}
    try:
        r = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard", params=params, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
        if r.status_code != 200: return []
        out = []
        for ev in r.json().get('events', []):
            comp = (ev.get('competitions') or [{}])[0]
            comps = comp.get('competitors', [])
            if len(comps) != 2: continue
            hc = next((c for c in comps if c.get('homeAway') == 'home'), comps[0])
            ac = next((c for c in comps if c.get('homeAway') == 'away'), comps[1])
            hm, am = match_team_name(hc.get('team', {}).get('displayName', ''), lc), match_team_name(ac.get('team', {}).get('displayName', ''), lc)
            if not hm or not am: continue
            odd0 = (comp.get('odds') or [{}])[0]
            ah_det = odd0.get('details')
            ml = odd0.get('moneyline') or {}
            e_ho = am_to_dec(((ml.get('home') or {}).get('open') or {}).get('odds'))
            e_hc = am_to_dec(((ml.get('home') or {}).get('close') or {}).get('odds')) or am_to_dec((odd0.get('homeTeamOdds') or {}).get('moneyLine'))
            e_ao = am_to_dec(((ml.get('away') or {}).get('open') or {}).get('odds'))
            e_ac = am_to_dec(((ml.get('away') or {}).get('close') or {}).get('odds')) or am_to_dec((odd0.get('awayTeamOdds') or {}).get('moneyLine'))
            e_dc = am_to_dec(((ml.get('draw') or {}).get('close') or {}).get('odds')) or am_to_dec((odd0.get('drawOdds') or {}).get('moneyLine'))
            e_o25 = am_to_dec((((odd0.get('total') or {}).get('over') or {}).get('close') or {}).get('odds'))
            st = ev.get('status', {}).get('type', {}).get('state', '')
            ven = (comp.get('venue') or {}).get('fullName')
            out.append((st, lc, hm, am, ev.get('id'), hc.get('score'), ac.get('score'), ah_det, (e_ho, e_hc, e_dc, e_ao, e_ac, e_o25), ven))
        return out
    except Exception: return []

day_list = [None] + [(now_utc + timedelta(days=d)).strftime('%Y%m%d') for d in range(-1, 6)]
with ThreadPoolExecutor(max_workers=12) as epool:
    futs = [epool.submit(_fetch_espn_one, lc, slug, dp) for lc, (_, _, slug, _) in LEAGUES.items() for dp in day_list]
    for fut in as_completed(futs):
        for st, lc, hm, am, eid, sc_h, sc_a, ah_det, eo_tup, ven in fut.result():
            if st == 'post':
                try: espn_finished[(lc, hm, am)] = (int(sc_h), int(sc_a))
                except Exception: pass
            elif st in ('pre', 'in'):
                espn_upcoming[(lc, hm, am)] = eid
                if ah_det: espn_ah[(lc, hm, am)] = str(ah_det)
                if eo_tup and eo_tup[1]: espn_live_odds[(lc, hm, am)] = eo_tup
                if ven: espn_venues[(lc, hm, am)] = ven

raw_lookup = {(r['LeagueCode'], r['HomeTeam'], r['AwayTeam'], r['Date'].strftime('%Y-%m-%d')): (int(r['FTHG']), int(r['FTAG'])) for _, r in raw_df.tail(550).iterrows()}
pitch_fin = {(r['lc'], r['h'], r['a'], r['date']): (r['sh'], r['sa']) for r in pitch_cache['matches'].values() if r.get('sh') is not None}
def check_pick_won(pick_code, hg, ag):
    return {'1': hg > ag, 'X': hg == ag, '2': ag > hg, '1X': hg >= ag, 'X2': ag >= hg, 'Over 1.5': (hg + ag) >= 2, 'Over 2.5': (hg + ag) >= 3, 'Under 2.5': (hg + ag) <= 2, 'BTTS': (hg > 0 and ag > 0), 'Under 3.5': (hg + ag) <= 3}.get(pick_code)

for item in history_list:
    if item.get('status') == 'PENDING':
        lc, hm, am = item['league_code'], item['home_team'], item['away_team']
        sp = espn_finished.get((lc, hm, am))
        if not sp:
            m_date = pd.to_datetime(item['kickoff_utc']).tz_localize(None)
            for delta in [0, -1, 1]:
                ds = (m_date + timedelta(days=delta)).strftime('%Y-%m-%d')
                if (lc, hm, am, ds) in raw_lookup: sp = raw_lookup[(lc, hm, am, ds)]; break
                if (lc, clean_str(hm), clean_str(am), ds) in pitch_fin: sp = pitch_fin[(lc, clean_str(hm), clean_str(am), ds)]; break
        if sp:
            item['actual_score'] = f"{sp[0]} - {sp[1]}"
            item['status'] = 'WON' if check_pick_won(item['best_pick']['market'], sp[0], sp[1]) else 'LOST'

need_odds_refresh = True
if odds_cache.get('last_fetch_utc') and odds_cache.get('events_by_league'):
    try:
        last_dt = datetime.fromisoformat(odds_cache['last_fetch_utc'])
        if last_dt.tzinfo is None: last_dt = last_dt.replace(tzinfo=timezone.utc)
        if (now_utc - last_dt) < timedelta(hours=18): need_odds_refresh = False
    except Exception: pass

remaining_credits = odds_cache.get('remaining_credits', 500)
if need_odds_refresh and ODDS_API_KEY:
    new_cache = {}
    for lc, (_, sport_key, _, _) in LEAGUES.items():
        mk = 'h2h,totals' if (lc in TOP_TOTALS_LEAGUES and remaining_credits > 180) else 'h2h'
        try:
            resp = requests.get(f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/", params={'apiKey': ODDS_API_KEY, 'regions': 'eu', 'markets': mk, 'oddsFormat': 'decimal'}, timeout=20)
            if 'x-requests-remaining' in resp.headers: remaining_credits = int(float(resp.headers['x-requests-remaining']))
            new_cache[lc] = resp.json() if resp.status_code == 200 else odds_cache.get('events_by_league', {}).get(lc, [])
        except Exception: new_cache[lc] = odds_cache.get('events_by_league', {}).get(lc, [])
    odds_cache = {'last_fetch_utc': now_utc.isoformat(), 'remaining_credits': remaining_credits, 'events_by_league': new_cache}

def find_pitch_upcoming_ev(lc, ch, ca):
    if (lc, ch, ca) in pitch_upcoming: return pitch_upcoming[(lc, ch, ca)]
    for _, ph, pa in [k for k in pitch_upcoming if k[0] == lc]:
        if difflib.SequenceMatcher(None, ch, ph).ratio() > 0.68 and difflib.SequenceMatcher(None, ca, pa).ratio() > 0.68:
            return pitch_upcoming[(lc, ph, pa)]
    return None

def fetch_lineup_and_meta(espn_slug, espn_eid, pitch_ev):
    info = {'lineup_confirmed': False, 'form_h': None, 'form_a': None, 'coach_h': None, 'coach_a': None,
            'xi_h_names': [], 'xi_a_names': [], 'xi_h_ids': [], 'xi_a_ids': [], 'inj_h': 0, 'inj_a': 0, 'ref': None, 'stadium': None}
    if pitch_ev and PITCH_API_KEY:
        try:
            det = requests.get(f"https://api.pitchapi.dev/v1/matches/{pitch_ev['id']}", headers=PITCH_HEADERS, timeout=10).json().get('data', {})
            info['ref'], info['stadium'] = det.get('referee'), det.get('stadium')
            lu = requests.get(f"https://api.pitchapi.dev/v1/matches/{pitch_ev['id']}/lineups", headers=PITCH_HEADERS, timeout=10).json().get('data', {})
            lh, la = lu.get('home') or {}, lu.get('away') or {}
            info['form_h'], info['form_a'] = lh.get('formation'), la.get('formation')
            info['coach_h'], info['coach_a'] = (lh.get('coach') or {}).get('name'), (la.get('coach') or {}).get('name')
            sh, sa = lh.get('starters') or [], la.get('starters') or []
            info['xi_h_names'] = [p.get('name', '') for p in sh if p.get('name')][:11]; info['xi_a_names'] = [p.get('name', '') for p in sa if p.get('name')][:11]
            info['xi_h_ids'] = [p.get('player_id') for p in sh if p.get('player_id')]; info['xi_a_ids'] = [p.get('player_id') for p in sa if p.get('player_id')]
            if lh.get('confirmed') and la.get('confirmed') and len(sh) >= 11 and len(sa) >= 11: info['lineup_confirmed'] = True
        except Exception: pass
    if espn_eid:
        try:
            data = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slug}/summary", params={'event': espn_eid}, timeout=10).json()
            gi = data.get('gameInfo') or {}
            if not info['stadium'] and (gi.get('venue') or {}).get('fullName'): info['stadium'] = gi['venue']['fullName']
            if not info['ref'] and (gi.get('officials') or []): info['ref'] = (gi['officials'][0] or {}).get('displayName')
            rosters = data.get('rosters') or []
            cnt_h = cnt_a = 0
            for idx_r, rost in enumerate(rosters[:2]):
                side = rost.get('homeAway') or ('home' if idx_r == 0 else 'away')
                st = [p for p in (rost.get('roster') or []) if p.get('starter')]
                names = [p.get('athlete', {}).get('displayName', '') for p in st if p.get('athlete', {}).get('displayName')]
                if side == 'home': cnt_h, info['form_h'] = len(st), info['form_h'] or rost.get('formation'); info['xi_h_names'] = info['xi_h_names'] or names[:11]
                else: cnt_a, info['form_a'] = len(st), info['form_a'] or rost.get('formation'); info['xi_a_names'] = info['xi_a_names'] or names[:11]
            if cnt_h >= 11 and cnt_a >= 11: info['lineup_confirmed'] = True
            injs = data.get('injuries') or []
            if len(injs) >= 2: info['inj_h'], info['inj_a'] = len(injs[0].get('injuries') or []), len(injs[1].get('injuries') or [])
        except Exception: pass
    return info

predictions_out, horizon_utc = [], now_utc + timedelta(days=5)
existing_hist_ids = {h['match_id'] for h in history_list}

for lc, (lname, _, espn_slug, _) in LEAGUES.items():
    for ev in odds_cache.get('events_by_league', {}).get(lc, []):
        try:
            kickoff = datetime.fromisoformat(ev['commence_time'].replace('Z', '+00:00'))
            if not (now_utc - timedelta(minutes=15) <= kickoff <= horizon_utc): continue
            h_matched, a_matched = match_team_name(ev['home_team'], lc), match_team_name(ev['away_team'], lc)
            if not h_matched or not a_matched: continue

            ht, at = teams[h_matched], teams[a_matched]
            ch, ca = clean_str(h_matched), clean_str(a_matched)
            lg_h, lg_a = league_avg[lc]
            pitch_ev = find_pitch_upcoming_ev(lc, ch, ca)
            espn_eid = espn_upcoming.get((lc, h_matched, a_matched))
            meta_info = {'lineup_confirmed': False, 'form_h': None, 'form_a': None, 'coach_h': None, 'coach_a': None,
                         'xi_h_names': [], 'xi_a_names': [], 'xi_h_ids': [], 'xi_a_ids': [], 'inj_h': 0, 'inj_a': 0, 'ref': None, 'stadium': None}
            if (kickoff - now_utc) <= timedelta(hours=12):
                meta_info = fetch_lineup_and_meta(espn_slug, espn_eid, pitch_ev)

            h_ol, d_ol, a_ol, o25_l, u25_l = [], [], [], [], []
            pin_h = pin_d = pin_a = pin_o25 = pin_u25 = None
            for bm in ev.get('bookmakers', []):
                is_pin = (bm.get('key') == 'pinnacle')
                for mk in bm.get('markets', []):
                    if mk.get('key') == 'h2h':
                        omap = {o['name']: o['price'] for o in mk.get('outcomes', [])}
                        oh, od, oa = omap.get(ev['home_team']), omap.get('Draw'), omap.get(ev['away_team'])
                        if oh and od and oa:
                            h_ol.append(oh); d_ol.append(od); a_ol.append(oa)
                            if is_pin: pin_h, pin_d, pin_a = oh, od, oa
                    elif mk.get('key') == 'totals':
                        for o in mk.get('outcomes', []):
                            if o.get('point') == 2.5:
                                if o['name'] == 'Over': o25_l.append(o['price']); pin_o25 = o['price'] if is_pin else pin_o25
                                elif o['name'] == 'Under': u25_l.append(o['price']); pin_u25 = o['price'] if is_pin else pin_u25

            cur_h = pin_h or (float(np.mean(h_ol)) if h_ol else np.nan); cur_d = pin_d or (float(np.mean(d_ol)) if d_ol else np.nan)
            cur_a = pin_a or (float(np.mean(a_ol)) if a_ol else np.nan); cur_o25 = pin_o25 or (float(np.mean(o25_l)) if o25_l else np.nan)
            cur_u25 = pin_u25 or (float(np.mean(u25_l)) if u25_l else np.nan)
            mid = ev['id']
            if mid not in odds_hist and pd.notna(cur_h) and pd.notna(cur_a):
                odds_hist[mid] = {'open_h': cur_h, 'open_d': cur_d, 'open_a': cur_a, 'first_seen': now_utc.isoformat()}
            open_h, open_a = odds_hist.get(mid, {}).get('open_h'), odds_hist.get(mid, {}).get('open_a')
            eo = espn_live_odds.get((lc, h_matched, a_matched))
            if eo:
                if eo[1]: cur_h = round(0.5 * cur_h + 0.5 * eo[1], 2) if pd.notna(cur_h) else eo[1]
                if eo[2]: cur_d = round(0.5 * cur_d + 0.5 * eo[2], 2) if pd.notna(cur_d) else eo[2]
                if eo[4]: cur_a = round(0.5 * cur_a + 0.5 * eo[4], 2) if pd.notna(cur_a) else eo[4]
                if eo[5] and pd.isna(cur_o25): cur_o25 = eo[5]
            drop_h = round(((cur_h - open_h) / open_h) * 100, 1) if open_h and pd.notna(cur_h) else 0.0
            drop_a = round(((cur_a - open_a) / open_a) * 100, 1) if open_a and pd.notna(cur_a) else 0.0
            if eo and eo[0] and eo[1]: drop_h = min(drop_h, round(((eo[1] - eo[0]) / eo[0]) * 100, 1))
            if eo and eo[3] and eo[4]: drop_a = min(drop_a, round(((eo[4] - eo[3]) / eo[3]) * 100, 1))

            mkt_h = mkt_d = mkt_a = mkt_o25 = np.nan
            if pd.notna(cur_h) and pd.notna(cur_d) and pd.notna(cur_a):
                inv = np.array([1/cur_h, 1/cur_d, 1/cur_a]); pm = inv / inv.sum(); mkt_h, mkt_d, mkt_a = float(pm[0]), float(pm[1]), float(pm[2])
            if pd.notna(cur_o25) and pd.notna(cur_u25):
                inv2 = np.array([1/cur_o25, 1/cur_u25]); mkt_o25 = float((inv2 / inv2.sum())[0])

            naive_ko = pd.Timestamp(kickoff).tz_localize(None).normalize(); ko_str = naive_ko.strftime('%Y-%m-%d')
            travel_km = get_travel_km(h_matched, a_matched, lc)
            u_h, u_a = played_uefa_recently(ch, ko_str), played_uefa_recently(ca, ko_str)
            ref_name = meta_info['ref']; ref_cards = ref_stats[ref_name]['avg'] if (ref_name and ref_name in ref_stats) else 3.8
            h_rest = min(14, (naive_ko - ht['dates'][-1]).days) if ht['dates'] else 7
            a_rest = min(14, (naive_ko - at['dates'][-1]).days) if at['dates'] else 7
            h_14d = sum(1 for d in ht['dates'] if (naive_ko - d).days <= 14) + u_h
            a_14d = sum(1 for d in at['dates'] if (naive_ko - d).days <= 14) + u_a
            h_ppg5, a_ppg5 = (float(np.mean(ht['last5_pts'])) if ht['last5_pts'] else 1.35), (float(np.mean(at['last5_pts'])) if at['last5_pts'] else 1.35)
            h_sppg, a_sppg = (ht['season_pts'] / ht['season_games'] if ht['season_games'] > 0 else 1.35), (at['season_pts'] / at['season_games'] if at['season_games'] > 0 else 1.35)

            # الطقس + المدرب الجديد + الثنائية الهجومية + وزن اللاعبين
            prec_mm, wind_kmh = fetch_match_weather(h_matched, lc, ev['commence_time'])
            weather_fac = 0.94 if (prec_mm >= 2.5 or wind_kmh >= 32.0) else 1.0
            weather_note = f"🌧️ {prec_mm}mm" if prec_mm >= 2.5 else (f"💨 {wind_kmh}km/h" if wind_kmh >= 32.0 else "☀️ صافٍ")

            ch_rec, ca_rec = pitch_cache['team_coaches'].get(ch, {}), pitch_cache['team_coaches'].get(ca, {})
            new_coach_h = bool((meta_info['coach_h'] and ch_rec.get('coach') and ch_rec.get('coach') != meta_info['coach_h']) or (ch_rec.get('changed') and ch_rec.get('games', 10) <= 4))
            new_coach_a = bool((meta_info['coach_a'] and ca_rec.get('coach') and ca_rec.get('coach') != meta_info['coach_a']) or (ca_rec.get('changed') and ca_rec.get('games', 10) <= 4))
            coach_fac_h, coach_fac_a = (1.05 if new_coach_h else 1.0), (1.05 if new_coach_a else 1.0)

            xi_str_h, xi_pct_h, duo_h_note = compute_player_and_duo(ch, meta_info['xi_h_ids']) if meta_info['lineup_confirmed'] else (1.0, 100, None)
            xi_str_a, xi_pct_a, duo_a_note = compute_player_and_duo(ca, meta_info['xi_a_ids']) if meta_info['lineup_confirmed'] else (1.0, 100, None)
            eff_att_h, eff_def_h = ht['att_h'] * xi_str_h * coach_fac_h, ht['def_h'] / xi_str_h
            eff_att_a, eff_def_a = at['att_a'] * xi_str_a * coach_fac_a, at['def_a'] / xi_str_a

            clash_set_h = ht['set_share_ema'] * (100.0 - at['aer_pct_ema']); clash_set_a = at['set_share_ema'] * (100.0 - ht['aer_pct_ema'])
            clash_press_h = max(0.0, 15.0 - ht['ppda_ema']) * at['own_pass_ema']; clash_press_a = max(0.0, 15.0 - at['ppda_ema']) * ht['own_pass_ema']
            tac_h = float(np.clip(1.0 + 0.03 * (ht['xt_for_ema'] - 1.50) + 0.002 * (clash_set_h - 12.0) + 0.015 * (clash_press_h - 1.6), 0.93, 1.07))
            tac_a = float(np.clip(1.0 + 0.03 * (at['xt_for_ema'] - 1.50) + 0.002 * (clash_set_a - 12.0) + 0.015 * (clash_press_a - 1.6), 0.93, 1.07))

            luck_fac_h = float(np.clip(1.0 - 0.04 * ht['luck_ema'], 0.94, 1.06))
            luck_fac_a = float(np.clip(1.0 - 0.04 * at['luck_ema'], 0.94, 1.06))
            exp_h = eff_att_h * eff_def_a * lg_h * tac_h * luck_fac_h * weather_fac * np.clip(1.0 - 0.02 * max(0, meta_info['inj_h'] - 2), 0.90, 1.0) * (0.96 if u_h else 1.0)
            exp_a = eff_att_a * eff_def_h * lg_a * tac_a * luck_fac_a * weather_fac * np.clip(1.0 - 0.02 * max(0, meta_info['inj_a'] - 2), 0.90, 1.0) * (0.96 if u_a else 1.0)
            p_h, p_d, p_a, p_o25, p_u25, p_btts, dc_matrix = dixon_coles_probs(exp_h, exp_a)

            row_x = pd.DataFrame([{
                'league_id': LEAGUE_IDS[lc], 'elo_h': ht['elo'] * xi_str_h, 'elo_a': at['elo'] * xi_str_a, 'elo_diff': (ht['elo'] * xi_str_h) - (at['elo'] * xi_str_a),
                'att_h': eff_att_h, 'def_h': eff_def_h, 'att_a': eff_att_a, 'def_a': eff_def_a, 'matchup_h': eff_att_h * eff_def_a, 'matchup_a': eff_att_a * eff_def_h,
                'h_xg_ema': ht['xg_for_ema'] * xi_str_h, 'h_xga_ema': ht['xg_ag_ema'] / xi_str_h, 'a_xg_ema': at['xg_for_ema'] * xi_str_a, 'a_xga_ema': at['xg_ag_ema'] / xi_str_a,
                'h_xgot_ema': ht['xgot_for_ema'] * xi_str_h, 'a_xgot_ema': at['xgot_for_ema'] * xi_str_a, 'h_xt_ema': ht['xt_for_ema'] * xi_str_h, 'a_xt_ema': at['xt_for_ema'] * xi_str_a,
                'h_ppda_ema': ht['ppda_ema'], 'a_ppda_ema': at['ppda_ema'], 'h_set_share': ht['set_share_ema'], 'a_set_share': at['set_share_ema'],
                'h_aer': ht['aer_pct_ema'], 'a_aer': at['aer_pct_ema'], 'clash_set_h': clash_set_h, 'clash_set_a': clash_set_a,
                'clash_press_h': clash_press_h, 'clash_press_a': clash_press_a, 'h_2h_ratio': ht['xg_2h_ema'], 'a_2h_ratio': at['xg_2h_ema'], 'h_luck': ht['luck_ema'], 'a_luck': at['luck_ema'], 'luck_diff': ht['luck_ema'] - at['luck_ema'], 'h_luck': ht['luck_ema'], 'a_luck': at['luck_ema'], 'luck_diff': ht['luck_ema'] - at['luck_ema'], 'date_ts': date,
                'h_g_ema': ht['g_for_ema'], 'h_ga_ema': ht['g_ag_ema'], 'a_g_ema': at['g_for_ema'], 'a_ga_ema': at['g_ag_ema'],
                'h_sot_ema': ht['sot_ema'], 'a_sot_ema': at['sot_ema'], 'h_corners_ema': ht['corners_ema'], 'a_corners_ema': at['corners_ema'],
                'h_cards_ema': ht['cards_ema'], 'a_cards_ema': at['cards_ema'], 'h_opp_adj': ht['opp_adj_ema'], 'a_opp_adj': at['opp_adj_ema'],
                'h_rest': h_rest, 'a_rest': a_rest, 'rest_diff': h_rest - a_rest, 'h_14d': h_14d, 'a_14d': a_14d,
                'travel_km': travel_km, 'uefa_h': u_h, 'uefa_a': u_a, 'ref_cards': ref_cards, 'h_ppg5': h_ppg5, 'a_ppg5': a_ppg5, 'h_sppg': h_sppg, 'a_sppg': a_sppg, 'sppg_diff': h_sppg - a_sppg,
                'dc_exp_h': exp_h, 'dc_exp_a': exp_a, 'exp_total_goals': exp_h + exp_a, 'dc_p_h': p_h, 'dc_p_d': p_d, 'dc_p_a': p_a, 'dc_p_o25': p_o25, 'dc_p_u25': p_u25, 'dc_p_btts': p_btts,
                'mkt_p_h': mkt_h, 'mkt_p_d': mkt_d, 'mkt_p_a': mkt_a, 'mkt_p_o25': mkt_o25,
                'edge_dc_mkt_h': p_h - mkt_h if pd.notna(mkt_h) else np.nan, 'edge_dc_mkt_a': p_a - mkt_a if pd.notna(mkt_a) else np.nan, 'edge_dc_mkt_o25': p_o25 - mkt_o25 if pd.notna(mkt_o25) else np.nan,
            }])[feature_cols]

            dc_map = {'dc_p_h': p_h, 'dc_p_d': p_d, 'dc_p_a': p_a, 'dc_p_o25': p_o25, 'dc_p_u25': p_u25, 'dc_p_btts': p_btts}
            odds_map = {'1': cur_h, 'X': cur_d, '2': cur_a, 'Over 2.5': cur_o25, 'Under 2.5': cur_u25, 'BTTS': np.nan}
            mkt_prob_map = {'1': mkt_h, 'X': mkt_d, '2': mkt_a, 'Over 2.5': mkt_o25, 'Under 2.5': (1.0 - mkt_o25 if pd.notna(mkt_o25) else np.nan), 'BTTS': np.nan}

            market_preds = []
            for m_code, (m_xgb, m_lgb, meta, dc_col) in models.items():
                px, pl, pdc = float(m_xgb.predict_proba(row_x)[:, 1][0]), float(m_lgb.predict_proba(row_x)[:, 1][0]), dc_map[dc_col]
                raw_prob = float(np.clip(meta.predict_proba(np.array([[pdc, px, pl]]))[:, 1][0], 0.02, 0.98))
                mp = mkt_prob_map.get(m_code, np.nan)
                prob = (0.62 * raw_prob + 0.38 * float(mp)) if pd.notna(mp) else raw_prob
                spread = float(np.std([pdc, px, pl]))
                odd_v = odds_map.get(m_code, np.nan)
                edge = round((prob - mp) * 100, 1) if pd.notna(mp) else 0.0
                kelly_pct = 0.0
                if pd.notna(odd_v) and odd_v > 1.05 and edge > 0.0:
                    b = float(odd_v) - 1.0
                    kelly_pct = round(float(np.clip(0.25 * ((b * prob - (1.0 - prob)) / b) * 100.0, 0.0, 5.0)), 1)
                market_preds.append({
                    'market': m_code, 'confidence': round(prob * 100, 1), 'consensus_agreed': spread <= 0.08,
                    'spread': round(spread, 3), 'edge_pct': edge, 'odds': round(float(odd_v), 2) if pd.notna(odd_v) else None, 'kelly_pct': kelly_pct
                })

            anomaly = (drop_h <= -20.0 or drop_a <= -20.0)
            anomaly_note = f"⚠️ هبوط سوق شاذ ({min(drop_h, drop_a)}%) — يُنصح بالحذر" if anomaly else None
            strong_picks = [x for x in market_preds if x['consensus_agreed'] and x['confidence'] >= 55.0 and x['edge_pct'] >= -1.5]
            strong_picks.sort(key=lambda x: (x['confidence'] + max(0.0, x['edge_pct']) * 1.5), reverse=True)
            agreed = sorted([x for x in market_preds if x['consensus_agreed'] and x['confidence'] >= 52.0], key=lambda x: x['confidence'], reverse=True)
            if anomaly:
                best_pick = agreed[0] if agreed else sorted(market_preds, key=lambda x: x['confidence'], reverse=True)[0]
                no_bet = True
            elif strong_picks:
                best_pick = strong_picks[0]; no_bet = False
            elif agreed:
                best_pick = agreed[0]; no_bet = False
            else:
                best_pick = sorted(market_preds, key=lambda x: x['confidence'], reverse=True)[0]; no_bet = True

            best_score = pick_consistent_score(dc_matrix, best_pick['market'], no_bet)
            p1_raw = next(x['confidence'] for x in market_preds if x['market'] == '1')
            px_raw = next(x['confidence'] for x in market_preds if x['market'] == 'X')
            p2_raw = next(x['confidence'] for x in market_preds if x['market'] == '2')
            p_sum = max(1.0, p1_raw + px_raw + p2_raw)
            probs_1x2 = {'1': round(p1_raw / p_sum * 100, 1), 'X': round(px_raw / p_sum * 100, 1), '2': round(p2_raw / p_sum * 100, 1)}
            reeval_note = f"🔄 أُعيد التقييم (المضيف {xi_pct_h}% | الضيف {xi_pct_a}%)" if meta_info['lineup_confirmed'] else None
            if duo_h_note or duo_a_note:
                reeval_note = (reeval_note or "") + f" • {duo_h_note or ''} {duo_a_note or ''}".strip()

            predictions_out.append({
                'match_id': mid, 'league_code': lc, 'league_name': lname, 'kickoff_utc': ev['commence_time'],
                'espn_id': espn_eid, 'espn_slug': espn_slug, 'home_team': h_matched, 'away_team': a_matched,
                'home_logo': find_team_logo(ch), 'away_logo': find_team_logo(ca),
                'no_clear_edge': no_bet, 'anomaly_warning': anomaly, 'anomaly_note': anomaly_note,
                'is_sniper': bool((not no_bet) and (not anomaly) and best_pick['confidence'] >= 60.0 and best_pick['spread'] <= 0.055 and best_pick['edge_pct'] >= 2.0 and not (best_pick['market'] == '1' and u_h) and not (best_pick['market'] == '2' and u_a)),
                'is_vip_consensus': (not no_bet) and best_pick['confidence'] >= 60.0 and best_pick['edge_pct'] >= 1.5,
                'lineup_confirmed': meta_info['lineup_confirmed'], 'reevaluated': meta_info['lineup_confirmed'], 'reeval_note': reeval_note,
                'lineup': {
                    'formation_home': meta_info['form_h'], 'formation_away': meta_info['form_a'],
                    'coach_home': meta_info['coach_h'], 'coach_away': meta_info['coach_a'],
                    'new_coach_home': bool(new_coach_h), 'new_coach_away': bool(new_coach_a),
                    'xi_pct_home': xi_pct_h, 'xi_pct_away': xi_pct_a,
                    'starters_home': meta_info['xi_h_names'], 'starters_away': meta_info['xi_a_names'],
                    'injuries_home': meta_info['inj_h'], 'injuries_away': meta_info['inj_a']
                },
                'best_pick': best_pick, 'probs_1x2': probs_1x2, 'high_confidence_picks': strong_picks or agreed, 'predicted_score': best_score,
                'analytics': {
                    'elo_home': round(ht['elo']), 'elo_away': round(at['elo']),
                    'exp_goals_home': round(exp_h, 2), 'exp_goals_away': round(exp_a, 2),
                    'xg_form_home': round(ht['xg_for_ema'], 2), 'xg_form_away': round(at['xg_for_ema'], 2),
                    'xgot_home': round(ht['xgot_for_ema'], 2), 'xgot_away': round(at['xgot_for_ema'], 2),
                    'xt_home': round(ht['xt_for_ema'], 2), 'xt_away': round(at['xt_for_ema'], 2),
                    'ppda_home': round(ht['ppda_ema'], 1), 'ppda_away': round(at['ppda_ema'], 1),
                    'h_2h_ratio': round(ht['xg_2h_ema'] * 100), 'a_2h_ratio': round(at['xg_2h_ema'] * 100),
                    'travel_km': int(travel_km), 'uefa_fatigue_home': bool(u_h), 'uefa_fatigue_away': bool(u_a),
                    'weather': weather_note, 'asian_line': espn_ah.get((lc, h_matched, a_matched)),
                    'referee': ref_name, 'referee_cards_avg': round(ref_cards, 1), 'stadium': meta_info['stadium'] or espn_venues.get((lc, h_matched, a_matched)),
                    'rest_days_home': int(h_rest), 'rest_days_away': int(a_rest),
                    'odds': {'home': round(cur_h, 2) if pd.notna(cur_h) else None, 'draw': round(cur_d, 2) if pd.notna(cur_d) else None,
                             'away': round(cur_a, 2) if pd.notna(cur_a) else None, 'over25': round(cur_o25, 2) if pd.notna(cur_o25) else None,
                             'drop_home_pct': drop_h, 'drop_away_pct': drop_a}
                }
            })
            if (not no_bet) and best_pick['confidence'] >= 58.0 and best_pick['edge_pct'] >= 0.5 and mid not in existing_hist_ids:
                history_list.append({'match_id': mid, 'league_code': lc, 'league_name': lname, 'kickoff_utc': ev['commence_time'],
                                     'home_team': h_matched, 'away_team': a_matched, 'best_pick': best_pick, 'actual_score': None, 'status': 'PENDING'})
                existing_hist_ids.add(mid)
        except Exception as e:
            print(f"   ⚠️ {ev.get('home_team')}: {e}")

predictions_out.sort(key=lambda x: (int(x['no_clear_edge']), -int(x['lineup_confirmed']), -x['best_pick']['confidence'], x['kickoff_utc']))
history_list = sorted(history_list, key=lambda x: x['kickoff_utc'], reverse=True)[:300]
settled = [h for h in history_list if h['status'] in ('WON', 'LOST')]
won_cnt = sum(1 for h in settled if h['status'] == 'WON')
roi_list = [((h['best_pick'].get('odds') or 1.85) - 1.0) if h['status'] == 'WON' else -1.0 for h in settled]
roi_pct = round((sum(roi_list) / len(roi_list)) * 100, 1) if roi_list else 0.0

stats_out = {
    'updated_at_utc': now_utc.isoformat(), 'total_upcoming': len(predictions_out),
    'vip_high_confidence_count': sum(1 for p in predictions_out if p['is_vip_consensus']),
    'sniper_count': sum(1 for p in predictions_out if p.get('is_sniper')),
    'lineups_confirmed_count': sum(1 for p in predictions_out if p['lineup_confirmed']),
    'verified_picks_total': len(settled), 'verified_picks_won': won_cnt,
    'live_win_rate_pct': round((won_cnt / len(settled)) * 100, 1) if settled else 0.0, 'live_roi_pct': roi_pct
}

with open('predictions.json', 'w', encoding='utf-8') as f: json.dump({'stats': stats_out, 'matches': predictions_out}, f, ensure_ascii=False, indent=2)
with open('history.json', 'w', encoding='utf-8') as f: json.dump(history_list, f, ensure_ascii=False, indent=2)
with open('odds_history.json', 'w', encoding='utf-8') as f: json.dump(odds_hist, f, ensure_ascii=False, indent=2)
with open('odds_cache.json', 'w', encoding='utf-8') as f: json.dump(odds_cache, f, ensure_ascii=False)
with open('pitch_stats_cache.json', 'w', encoding='utf-8') as f: json.dump(pitch_cache, f, ensure_ascii=False)

NTFY_TOPIC = os.environ.get('NTFY_TOPIC', '').strip()
if NTFY_TOPIC:
    ntfy_sent = set(load_json('ntfy_sent.json', []))
    for p_item in predictions_out:
        bp = p_item['best_pick']
        try:
            if p_item['lineup_confirmed'] and f"L_{p_item['match_id']}" not in ntfy_sent:
                msg = f"التشكيلة مؤكدة | {bp['market']} ({bp['confidence']}% | Kelly {bp.get('kelly_pct',0)}%)"
                requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=msg.encode('utf-8'), headers={"Title": f"Lineup: {p_item['home_team']} vs {p_item['away_team']}".encode("ascii","ignore").decode(), "Priority": "high"}, timeout=8)
                ntfy_sent.add(f"L_{p_item['match_id']}")
            elif p_item['is_vip_consensus'] and f"V_{p_item['match_id']}" not in ntfy_sent:
                msg = f"{bp['market']} ({bp['confidence']}% | @{bp.get('odds') or '-'} | Kelly {bp.get('kelly_pct',0)}%)"
                requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=msg.encode('utf-8'), headers={"Title": f"VIP: {p_item['home_team']} vs {p_item['away_team']}".encode("ascii","ignore").decode()}, timeout=8)
                ntfy_sent.add(f"V_{p_item['match_id']}")
        except Exception: pass
    with open('ntfy_sent.json', 'w', encoding='utf-8') as f: json.dump(list(ntfy_sent)[-400:], f)

print(f"   -> NTFY active: {bool(NTFY_TOPIC)}")
print(f"✅ v8.1 جاهز! مباريات: {len(predictions_out)} | تشكيلات: {stats_out['lineups_confirmed_count']} | ROI: {roi_pct}%")

feature_cols = [
    'league_id', 'elo_h', 'elo_a', 'elo_diff', 'att_h', 'def_h', 'att_a', 'def_a', 'matchup_h', 'matchup_a',
    'h_xg_ema', 'h_xga_ema', 'a_xg_ema', 'a_xga_ema', 'h_xgot_ema', 'a_xgot_ema', 'h_xt_ema', 'a_xt_ema', 'h_ppda_ema', 'a_ppda_ema',
    'h_set_share', 'a_set_share', 'h_aer', 'a_aer', 'clash_set_h', 'clash_set_a', 'clash_press_h', 'clash_press_a', 'h_2h_ratio', 'a_2h_ratio', 'h_luck', 'a_luck', 'luck_diff',
    'h_g_ema', 'h_ga_ema', 'a_g_ema', 'a_ga_ema', 'h_sot_ema', 'a_sot_ema', 'h_corners_ema', 'a_corners_ema',
    'h_cards_ema', 'a_cards_ema', 'h_opp_adj', 'a_opp_adj', 'h_rest', 'a_rest', 'rest_diff', 'h_14d', 'a_14d',
    'travel_km', 'uefa_h', 'uefa_a', 'ref_cards', 'h_ppg5', 'a_ppg5', 'h_sppg', 'a_sppg', 'sppg_diff',
    'dc_exp_h', 'dc_exp_a', 'exp_total_goals', 'dc_p_h', 'dc_p_d', 'dc_p_a', 'dc_p_o25', 'dc_p_u25', 'dc_p_btts',
    'mkt_p_h', 'mkt_p_d', 'mkt_p_a', 'mkt_p_o25', 'edge_dc_mkt_h', 'edge_dc_mkt_a', 'edge_dc_mkt_o25'
]
MARKETS = {
    '1': ('y_home', 'dc_p_h'), 'X': ('y_draw', 'dc_p_d'), '2': ('y_away', 'dc_p_a'),
    'Over 2.5': ('y_o25', 'dc_p_o25'), 'Under 2.5': ('y_u25', 'dc_p_u25'), 'BTTS': ('y_btts', 'dc_p_btts'),
}
split_idx = int(len(feat_df) * 0.85)
tr_df, cal_df = feat_df.iloc[:split_idx], feat_df.iloc[split_idx:]
tr_days = (tr_df['date_ts'].max() - tr_df['date_ts']).dt.days.clip(lower=0)
tr_weights = np.exp(-0.0016 * tr_days).values
models = {}
for m_code, (y_col, dc_col) in MARKETS.items():
    m_xgb = xgb.XGBClassifier(n_estimators=280, max_depth=3, min_child_weight=15, learning_rate=0.025, subsample=0.8, colsample_bytree=0.75, reg_lambda=3.0, eval_metric='logloss', random_state=42, n_jobs=-1).fit(tr_df[feature_cols], tr_df[y_col], sample_weight=tr_weights)
    m_lgb = lgb.LGBMClassifier(n_estimators=280, num_leaves=10, max_depth=3, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.75, reg_lambda=3.0, random_state=42, verbose=-1, n_jobs=-1).fit(tr_df[feature_cols], tr_df[y_col], sample_weight=tr_weights)
    meta = CalibratedClassifierCV(LogisticRegression(C=1.0), method='sigmoid', cv=5).fit(np.column_stack([cal_df[dc_col].values, m_xgb.predict_proba(cal_df[feature_cols])[:, 1], m_lgb.predict_proba(cal_df[feature_cols])[:, 1]]), cal_df[y_col])
    models[m_code] = (m_xgb, m_lgb, meta, dc_col)

def match_team_name(api_name, league_code):
    known = list(league_teams.get(league_code, []))
    if not known: return None
    norm_api, norm_map = clean_str(api_name), {clean_str(k): k for k in known}
    if norm_api in norm_map: return norm_map[norm_api]
    close = difflib.get_close_matches(norm_api, list(norm_map.keys()), n=1, cutoff=0.50)
    return norm_map[close[0]] if close else None

def find_team_logo(team_clean):
    if team_clean in pitch_cache['team_logos']: return pitch_cache['team_logos'][team_clean]
    close = difflib.get_close_matches(team_clean, list(pitch_cache['team_logos'].keys()), n=1, cutoff=0.65)
    return pitch_cache['team_logos'][close[0]] if close else None

def compute_player_and_duo(team_clean, announced_ids):
    if not announced_ids: return 1.0, 100, None
    w_map = pitch_cache.get('team_player_weights', {}).get(team_clean, {})
    factor, pct = 1.0, 100
    if len(w_map) >= 11:
        top11_sum = sum(sorted(w_map.values(), reverse=True)[:11])
        if top11_sum > 0:
            ratio = sum(w_map.get(pid, 0.12) for pid in announced_ids[:11]) / top11_sum
            factor, pct = float(np.clip(0.78 + 0.22 * ratio, 0.78, 1.04)), int(np.clip(round(ratio * 100), 60, 105))
    duo = pitch_cache.get('team_duo', {}).get(team_clean, {})
    fin_id, cre_id = duo.get('fin'), duo.get('cre')
    duo_note = None
    if fin_id and cre_id:
        ann = set(announced_ids)
        if fin_id in ann and cre_id in ann: factor *= 1.03; duo_note = "🔗 الثنائي الهجومي مكتمل"
        elif fin_id not in ann: factor *= 0.94; duo_note = "⚠️ غياب الهداف الأول"
        elif cre_id not in ann: factor *= 0.96; duo_note = "⚠️ غياب صانع الألعاب"
    return float(np.clip(factor, 0.76, 1.06)), pct, duo_note

odds_hist = load_json('odds_history.json', {})
odds_cache = load_json('odds_cache.json', {'last_fetch_utc': None, 'events_by_league': {}})
history_list = load_json('history.json', [])
now_utc = datetime.now(timezone.utc)

espn_finished, espn_upcoming, espn_ah, espn_live_odds, espn_venues = {}, {}, {}, {}, {}
def _fetch_espn_one(lc, slug, d_param):
    params = {'dates': d_param} if d_param else {}
    try:
        r = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard", params=params, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
        if r.status_code != 200: return []
        out = []
        for ev in r.json().get('events', []):
            comp = (ev.get('competitions') or [{}])[0]
            comps = comp.get('competitors', [])
            if len(comps) != 2: continue
            hc = next((c for c in comps if c.get('homeAway') == 'home'), comps[0])
            ac = next((c for c in comps if c.get('homeAway') == 'away'), comps[1])
            hm, am = match_team_name(hc.get('team', {}).get('displayName', ''), lc), match_team_name(ac.get('team', {}).get('displayName', ''), lc)
            if not hm or not am: continue
            odd0 = (comp.get('odds') or [{}])[0]
            ah_det = odd0.get('details')
            ml = odd0.get('moneyline') or {}
            e_ho = am_to_dec(((ml.get('home') or {}).get('open') or {}).get('odds'))
            e_hc = am_to_dec(((ml.get('home') or {}).get('close') or {}).get('odds')) or am_to_dec((odd0.get('homeTeamOdds') or {}).get('moneyLine'))
            e_ao = am_to_dec(((ml.get('away') or {}).get('open') or {}).get('odds'))
            e_ac = am_to_dec(((ml.get('away') or {}).get('close') or {}).get('odds')) or am_to_dec((odd0.get('awayTeamOdds') or {}).get('moneyLine'))
            e_dc = am_to_dec(((ml.get('draw') or {}).get('close') or {}).get('odds')) or am_to_dec((odd0.get('drawOdds') or {}).get('moneyLine'))
            e_o25 = am_to_dec((((odd0.get('total') or {}).get('over') or {}).get('close') or {}).get('odds'))
            st = ev.get('status', {}).get('type', {}).get('state', '')
            ven = (comp.get('venue') or {}).get('fullName')
            out.append((st, lc, hm, am, ev.get('id'), hc.get('score'), ac.get('score'), ah_det, (e_ho, e_hc, e_dc, e_ao, e_ac, e_o25), ven))
        return out
    except Exception: return []

day_list = [None] + [(now_utc + timedelta(days=d)).strftime('%Y%m%d') for d in range(-1, 6)]
with ThreadPoolExecutor(max_workers=12) as epool:
    futs = [epool.submit(_fetch_espn_one, lc, slug, dp) for lc, (_, _, slug, _) in LEAGUES.items() for dp in day_list]
    for fut in as_completed(futs):
        for st, lc, hm, am, eid, sc_h, sc_a, ah_det, eo_tup, ven in fut.result():
            if st == 'post':
                try: espn_finished[(lc, hm, am)] = (int(sc_h), int(sc_a))
                except Exception: pass
            elif st in ('pre', 'in'):
                espn_upcoming[(lc, hm, am)] = eid
                if ah_det: espn_ah[(lc, hm, am)] = str(ah_det)
                if eo_tup and eo_tup[1]: espn_live_odds[(lc, hm, am)] = eo_tup
                if ven: espn_venues[(lc, hm, am)] = ven

raw_lookup = {(r['LeagueCode'], r['HomeTeam'], r['AwayTeam'], r['Date'].strftime('%Y-%m-%d')): (int(r['FTHG']), int(r['FTAG'])) for _, r in raw_df.tail(550).iterrows()}
pitch_fin = {(r['lc'], r['h'], r['a'], r['date']): (r['sh'], r['sa']) for r in pitch_cache['matches'].values() if r.get('sh') is not None}
def check_pick_won(pick_code, hg, ag):
    return {'1': hg > ag, 'X': hg == ag, '2': ag > hg, '1X': hg >= ag, 'X2': ag >= hg, 'Over 1.5': (hg + ag) >= 2, 'Over 2.5': (hg + ag) >= 3, 'Under 2.5': (hg + ag) <= 2, 'BTTS': (hg > 0 and ag > 0), 'Under 3.5': (hg + ag) <= 3}.get(pick_code)

for item in history_list:
    if item.get('status') == 'PENDING':
        lc, hm, am = item['league_code'], item['home_team'], item['away_team']
        sp = espn_finished.get((lc, hm, am))
        if not sp:
            m_date = pd.to_datetime(item['kickoff_utc']).tz_localize(None)
            for delta in [0, -1, 1]:
                ds = (m_date + timedelta(days=delta)).strftime('%Y-%m-%d')
                if (lc, hm, am, ds) in raw_lookup: sp = raw_lookup[(lc, hm, am, ds)]; break
                if (lc, clean_str(hm), clean_str(am), ds) in pitch_fin: sp = pitch_fin[(lc, clean_str(hm), clean_str(am), ds)]; break
        if sp:
            item['actual_score'] = f"{sp[0]} - {sp[1]}"
            item['status'] = 'WON' if check_pick_won(item['best_pick']['market'], sp[0], sp[1]) else 'LOST'

need_odds_refresh = True
if odds_cache.get('last_fetch_utc') and odds_cache.get('events_by_league'):
    try:
        last_dt = datetime.fromisoformat(odds_cache['last_fetch_utc'])
        if last_dt.tzinfo is None: last_dt = last_dt.replace(tzinfo=timezone.utc)
        if (now_utc - last_dt) < timedelta(hours=18): need_odds_refresh = False
    except Exception: pass

remaining_credits = odds_cache.get('remaining_credits', 500)
if need_odds_refresh and ODDS_API_KEY:
    new_cache = {}
    for lc, (_, sport_key, _, _) in LEAGUES.items():
        mk = 'h2h,totals' if (lc in TOP_TOTALS_LEAGUES and remaining_credits > 180) else 'h2h'
        try:
            resp = requests.get(f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/", params={'apiKey': ODDS_API_KEY, 'regions': 'eu', 'markets': mk, 'oddsFormat': 'decimal'}, timeout=20)
            if 'x-requests-remaining' in resp.headers: remaining_credits = int(float(resp.headers['x-requests-remaining']))
            new_cache[lc] = resp.json() if resp.status_code == 200 else odds_cache.get('events_by_league', {}).get(lc, [])
        except Exception: new_cache[lc] = odds_cache.get('events_by_league', {}).get(lc, [])
    odds_cache = {'last_fetch_utc': now_utc.isoformat(), 'remaining_credits': remaining_credits, 'events_by_league': new_cache}

def find_pitch_upcoming_ev(lc, ch, ca):
    if (lc, ch, ca) in pitch_upcoming: return pitch_upcoming[(lc, ch, ca)]
    for _, ph, pa in [k for k in pitch_upcoming if k[0] == lc]:
        if difflib.SequenceMatcher(None, ch, ph).ratio() > 0.68 and difflib.SequenceMatcher(None, ca, pa).ratio() > 0.68:
            return pitch_upcoming[(lc, ph, pa)]
    return None

def fetch_lineup_and_meta(espn_slug, espn_eid, pitch_ev):
    info = {'lineup_confirmed': False, 'form_h': None, 'form_a': None, 'coach_h': None, 'coach_a': None,
            'xi_h_names': [], 'xi_a_names': [], 'xi_h_ids': [], 'xi_a_ids': [], 'inj_h': 0, 'inj_a': 0, 'ref': None, 'stadium': None}
    if pitch_ev and PITCH_API_KEY:
        try:
            det = requests.get(f"https://api.pitchapi.dev/v1/matches/{pitch_ev['id']}", headers=PITCH_HEADERS, timeout=10).json().get('data', {})
            info['ref'], info['stadium'] = det.get('referee'), det.get('stadium')
            lu = requests.get(f"https://api.pitchapi.dev/v1/matches/{pitch_ev['id']}/lineups", headers=PITCH_HEADERS, timeout=10).json().get('data', {})
            lh, la = lu.get('home') or {}, lu.get('away') or {}
            info['form_h'], info['form_a'] = lh.get('formation'), la.get('formation')
            info['coach_h'], info['coach_a'] = (lh.get('coach') or {}).get('name'), (la.get('coach') or {}).get('name')
            sh, sa = lh.get('starters') or [], la.get('starters') or []
            info['xi_h_names'] = [p.get('name', '') for p in sh if p.get('name')][:11]; info['xi_a_names'] = [p.get('name', '') for p in sa if p.get('name')][:11]
            info['xi_h_ids'] = [p.get('player_id') for p in sh if p.get('player_id')]; info['xi_a_ids'] = [p.get('player_id') for p in sa if p.get('player_id')]
            if lh.get('confirmed') and la.get('confirmed') and len(sh) >= 11 and len(sa) >= 11: info['lineup_confirmed'] = True
        except Exception: pass
    if espn_eid:
        try:
            data = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slug}/summary", params={'event': espn_eid}, timeout=10).json()
            gi = data.get('gameInfo') or {}
            if not info['stadium'] and (gi.get('venue') or {}).get('fullName'): info['stadium'] = gi['venue']['fullName']
            if not info['ref'] and (gi.get('officials') or []): info['ref'] = (gi['officials'][0] or {}).get('displayName')
            rosters = data.get('rosters') or []
            cnt_h = cnt_a = 0
            for idx_r, rost in enumerate(rosters[:2]):
                side = rost.get('homeAway') or ('home' if idx_r == 0 else 'away')
                st = [p for p in (rost.get('roster') or []) if p.get('starter')]
                names = [p.get('athlete', {}).get('displayName', '') for p in st if p.get('athlete', {}).get('displayName')]
                if side == 'home': cnt_h, info['form_h'] = len(st), info['form_h'] or rost.get('formation'); info['xi_h_names'] = info['xi_h_names'] or names[:11]
                else: cnt_a, info['form_a'] = len(st), info['form_a'] or rost.get('formation'); info['xi_a_names'] = info['xi_a_names'] or names[:11]
            if cnt_h >= 11 and cnt_a >= 11: info['lineup_confirmed'] = True
            injs = data.get('injuries') or []
            if len(injs) >= 2: info['inj_h'], info['inj_a'] = len(injs[0].get('injuries') or []), len(injs[1].get('injuries') or [])
        except Exception: pass
    return info

predictions_out, horizon_utc = [], now_utc + timedelta(days=5)
existing_hist_ids = {h['match_id'] for h in history_list}

for lc, (lname, _, espn_slug, _) in LEAGUES.items():
    for ev in odds_cache.get('events_by_league', {}).get(lc, []):
        try:
            kickoff = datetime.fromisoformat(ev['commence_time'].replace('Z', '+00:00'))
            if not (now_utc - timedelta(minutes=15) <= kickoff <= horizon_utc): continue
            h_matched, a_matched = match_team_name(ev['home_team'], lc), match_team_name(ev['away_team'], lc)
            if not h_matched or not a_matched: continue

            ht, at = teams[h_matched], teams[a_matched]
            ch, ca = clean_str(h_matched), clean_str(a_matched)
            lg_h, lg_a = league_avg[lc]
            pitch_ev = find_pitch_upcoming_ev(lc, ch, ca)
            espn_eid = espn_upcoming.get((lc, h_matched, a_matched))
            meta_info = {'lineup_confirmed': False, 'form_h': None, 'form_a': None, 'coach_h': None, 'coach_a': None,
                         'xi_h_names': [], 'xi_a_names': [], 'xi_h_ids': [], 'xi_a_ids': [], 'inj_h': 0, 'inj_a': 0, 'ref': None, 'stadium': None}
            if (kickoff - now_utc) <= timedelta(hours=12):
                meta_info = fetch_lineup_and_meta(espn_slug, espn_eid, pitch_ev)

            h_ol, d_ol, a_ol, o25_l, u25_l = [], [], [], [], []
            pin_h = pin_d = pin_a = pin_o25 = pin_u25 = None
            for bm in ev.get('bookmakers', []):
                is_pin = (bm.get('key') == 'pinnacle')
                for mk in bm.get('markets', []):
                    if mk.get('key') == 'h2h':
                        omap = {o['name']: o['price'] for o in mk.get('outcomes', [])}
                        oh, od, oa = omap.get(ev['home_team']), omap.get('Draw'), omap.get(ev['away_team'])
                        if oh and od and oa:
                            h_ol.append(oh); d_ol.append(od); a_ol.append(oa)
                            if is_pin: pin_h, pin_d, pin_a = oh, od, oa
                    elif mk.get('key') == 'totals':
                        for o in mk.get('outcomes', []):
                            if o.get('point') == 2.5:
                                if o['name'] == 'Over': o25_l.append(o['price']); pin_o25 = o['price'] if is_pin else pin_o25
                                elif o['name'] == 'Under': u25_l.append(o['price']); pin_u25 = o['price'] if is_pin else pin_u25

            cur_h = pin_h or (float(np.mean(h_ol)) if h_ol else np.nan); cur_d = pin_d or (float(np.mean(d_ol)) if d_ol else np.nan)
            cur_a = pin_a or (float(np.mean(a_ol)) if a_ol else np.nan); cur_o25 = pin_o25 or (float(np.mean(o25_l)) if o25_l else np.nan)
            cur_u25 = pin_u25 or (float(np.mean(u25_l)) if u25_l else np.nan)
            mid = ev['id']
            if mid not in odds_hist and pd.notna(cur_h) and pd.notna(cur_a):
                odds_hist[mid] = {'open_h': cur_h, 'open_d': cur_d, 'open_a': cur_a, 'first_seen': now_utc.isoformat()}
            open_h, open_a = odds_hist.get(mid, {}).get('open_h'), odds_hist.get(mid, {}).get('open_a')
            eo = espn_live_odds.get((lc, h_matched, a_matched))
            if eo:
                if eo[1]: cur_h = round(0.5 * cur_h + 0.5 * eo[1], 2) if pd.notna(cur_h) else eo[1]
                if eo[2]: cur_d = round(0.5 * cur_d + 0.5 * eo[2], 2) if pd.notna(cur_d) else eo[2]
                if eo[4]: cur_a = round(0.5 * cur_a + 0.5 * eo[4], 2) if pd.notna(cur_a) else eo[4]
                if eo[5] and pd.isna(cur_o25): cur_o25 = eo[5]
            drop_h = round(((cur_h - open_h) / open_h) * 100, 1) if open_h and pd.notna(cur_h) else 0.0
            drop_a = round(((cur_a - open_a) / open_a) * 100, 1) if open_a and pd.notna(cur_a) else 0.0
            if eo and eo[0] and eo[1]: drop_h = min(drop_h, round(((eo[1] - eo[0]) / eo[0]) * 100, 1))
            if eo and eo[3] and eo[4]: drop_a = min(drop_a, round(((eo[4] - eo[3]) / eo[3]) * 100, 1))

            mkt_h = mkt_d = mkt_a = mkt_o25 = np.nan
            if pd.notna(cur_h) and pd.notna(cur_d) and pd.notna(cur_a):
                inv = np.array([1/cur_h, 1/cur_d, 1/cur_a]); pm = inv / inv.sum(); mkt_h, mkt_d, mkt_a = float(pm[0]), float(pm[1]), float(pm[2])
            if pd.notna(cur_o25) and pd.notna(cur_u25):
                inv2 = np.array([1/cur_o25, 1/cur_u25]); mkt_o25 = float((inv2 / inv2.sum())[0])

            naive_ko = pd.Timestamp(kickoff).tz_localize(None).normalize(); ko_str = naive_ko.strftime('%Y-%m-%d')
            travel_km = get_travel_km(h_matched, a_matched, lc)
            u_h, u_a = played_uefa_recently(ch, ko_str), played_uefa_recently(ca, ko_str)
            ref_name = meta_info['ref']; ref_cards = ref_stats[ref_name]['avg'] if (ref_name and ref_name in ref_stats) else 3.8
            h_rest = min(14, (naive_ko - ht['dates'][-1]).days) if ht['dates'] else 7
            a_rest = min(14, (naive_ko - at['dates'][-1]).days) if at['dates'] else 7
            h_14d = sum(1 for d in ht['dates'] if (naive_ko - d).days <= 14) + u_h
            a_14d = sum(1 for d in at['dates'] if (naive_ko - d).days <= 14) + u_a
            h_ppg5, a_ppg5 = (float(np.mean(ht['last5_pts'])) if ht['last5_pts'] else 1.35), (float(np.mean(at['last5_pts'])) if at['last5_pts'] else 1.35)
            h_sppg, a_sppg = (ht['season_pts'] / ht['season_games'] if ht['season_games'] > 0 else 1.35), (at['season_pts'] / at['season_games'] if at['season_games'] > 0 else 1.35)

            # الطقس + المدرب الجديد + الثنائية الهجومية + وزن اللاعبين
            prec_mm, wind_kmh = fetch_match_weather(h_matched, lc, ev['commence_time'])
            weather_fac = 0.94 if (prec_mm >= 2.5 or wind_kmh >= 32.0) else 1.0
            weather_note = f"🌧️ {prec_mm}mm" if prec_mm >= 2.5 else (f"💨 {wind_kmh}km/h" if wind_kmh >= 32.0 else "☀️ صافٍ")

            ch_rec, ca_rec = pitch_cache['team_coaches'].get(ch, {}), pitch_cache['team_coaches'].get(ca, {})
            new_coach_h = bool((meta_info['coach_h'] and ch_rec.get('coach') and ch_rec.get('coach') != meta_info['coach_h']) or (ch_rec.get('changed') and ch_rec.get('games', 10) <= 4))
            new_coach_a = bool((meta_info['coach_a'] and ca_rec.get('coach') and ca_rec.get('coach') != meta_info['coach_a']) or (ca_rec.get('changed') and ca_rec.get('games', 10) <= 4))
            coach_fac_h, coach_fac_a = (1.05 if new_coach_h else 1.0), (1.05 if new_coach_a else 1.0)

            xi_str_h, xi_pct_h, duo_h_note = compute_player_and_duo(ch, meta_info['xi_h_ids']) if meta_info['lineup_confirmed'] else (1.0, 100, None)
            xi_str_a, xi_pct_a, duo_a_note = compute_player_and_duo(ca, meta_info['xi_a_ids']) if meta_info['lineup_confirmed'] else (1.0, 100, None)
            eff_att_h, eff_def_h = ht['att_h'] * xi_str_h * coach_fac_h, ht['def_h'] / xi_str_h
            eff_att_a, eff_def_a = at['att_a'] * xi_str_a * coach_fac_a, at['def_a'] / xi_str_a

            clash_set_h = ht['set_share_ema'] * (100.0 - at['aer_pct_ema']); clash_set_a = at['set_share_ema'] * (100.0 - ht['aer_pct_ema'])
            clash_press_h = max(0.0, 15.0 - ht['ppda_ema']) * at['own_pass_ema']; clash_press_a = max(0.0, 15.0 - at['ppda_ema']) * ht['own_pass_ema']
            tac_h = float(np.clip(1.0 + 0.03 * (ht['xt_for_ema'] - 1.50) + 0.002 * (clash_set_h - 12.0) + 0.015 * (clash_press_h - 1.6), 0.93, 1.07))
            tac_a = float(np.clip(1.0 + 0.03 * (at['xt_for_ema'] - 1.50) + 0.002 * (clash_set_a - 12.0) + 0.015 * (clash_press_a - 1.6), 0.93, 1.07))

            luck_fac_h = float(np.clip(1.0 - 0.04 * ht['luck_ema'], 0.94, 1.06))
            luck_fac_a = float(np.clip(1.0 - 0.04 * at['luck_ema'], 0.94, 1.06))
            exp_h = eff_att_h * eff_def_a * lg_h * tac_h * luck_fac_h * weather_fac * np.clip(1.0 - 0.02 * max(0, meta_info['inj_h'] - 2), 0.90, 1.0) * (0.96 if u_h else 1.0)
            exp_a = eff_att_a * eff_def_h * lg_a * tac_a * luck_fac_a * weather_fac * np.clip(1.0 - 0.02 * max(0, meta_info['inj_a'] - 2), 0.90, 1.0) * (0.96 if u_a else 1.0)
            p_h, p_d, p_a, p_o25, p_u25, p_btts, dc_matrix = dixon_coles_probs(exp_h, exp_a)

            row_x = pd.DataFrame([{
                'league_id': LEAGUE_IDS[lc], 'elo_h': ht['elo'] * xi_str_h, 'elo_a': at['elo'] * xi_str_a, 'elo_diff': (ht['elo'] * xi_str_h) - (at['elo'] * xi_str_a),
                'att_h': eff_att_h, 'def_h': eff_def_h, 'att_a': eff_att_a, 'def_a': eff_def_a, 'matchup_h': eff_att_h * eff_def_a, 'matchup_a': eff_att_a * eff_def_h,
                'h_xg_ema': ht['xg_for_ema'] * xi_str_h, 'h_xga_ema': ht['xg_ag_ema'] / xi_str_h, 'a_xg_ema': at['xg_for_ema'] * xi_str_a, 'a_xga_ema': at['xg_ag_ema'] / xi_str_a,
                'h_xgot_ema': ht['xgot_for_ema'] * xi_str_h, 'a_xgot_ema': at['xgot_for_ema'] * xi_str_a, 'h_xt_ema': ht['xt_for_ema'] * xi_str_h, 'a_xt_ema': at['xt_for_ema'] * xi_str_a,
                'h_ppda_ema': ht['ppda_ema'], 'a_ppda_ema': at['ppda_ema'], 'h_set_share': ht['set_share_ema'], 'a_set_share': at['set_share_ema'],
                'h_aer': ht['aer_pct_ema'], 'a_aer': at['aer_pct_ema'], 'clash_set_h': clash_set_h, 'clash_set_a': clash_set_a,
                'clash_press_h': clash_press_h, 'clash_press_a': clash_press_a, 'h_2h_ratio': ht['xg_2h_ema'], 'a_2h_ratio': at['xg_2h_ema'], 'h_luck': ht['luck_ema'], 'a_luck': at['luck_ema'], 'luck_diff': ht['luck_ema'] - at['luck_ema'], 'h_luck': ht['luck_ema'], 'a_luck': at['luck_ema'], 'luck_diff': ht['luck_ema'] - at['luck_ema'], 'date_ts': date,
                'h_g_ema': ht['g_for_ema'], 'h_ga_ema': ht['g_ag_ema'], 'a_g_ema': at['g_for_ema'], 'a_ga_ema': at['g_ag_ema'],
                'h_sot_ema': ht['sot_ema'], 'a_sot_ema': at['sot_ema'], 'h_corners_ema': ht['corners_ema'], 'a_corners_ema': at['corners_ema'],
                'h_cards_ema': ht['cards_ema'], 'a_cards_ema': at['cards_ema'], 'h_opp_adj': ht['opp_adj_ema'], 'a_opp_adj': at['opp_adj_ema'],
                'h_rest': h_rest, 'a_rest': a_rest, 'rest_diff': h_rest - a_rest, 'h_14d': h_14d, 'a_14d': a_14d,
                'travel_km': travel_km, 'uefa_h': u_h, 'uefa_a': u_a, 'ref_cards': ref_cards, 'h_ppg5': h_ppg5, 'a_ppg5': a_ppg5, 'h_sppg': h_sppg, 'a_sppg': a_sppg, 'sppg_diff': h_sppg - a_sppg,
                'dc_exp_h': exp_h, 'dc_exp_a': exp_a, 'exp_total_goals': exp_h + exp_a, 'dc_p_h': p_h, 'dc_p_d': p_d, 'dc_p_a': p_a, 'dc_p_o25': p_o25, 'dc_p_u25': p_u25, 'dc_p_btts': p_btts,
                'mkt_p_h': mkt_h, 'mkt_p_d': mkt_d, 'mkt_p_a': mkt_a, 'mkt_p_o25': mkt_o25,
                'edge_dc_mkt_h': p_h - mkt_h if pd.notna(mkt_h) else np.nan, 'edge_dc_mkt_a': p_a - mkt_a if pd.notna(mkt_a) else np.nan, 'edge_dc_mkt_o25': p_o25 - mkt_o25 if pd.notna(mkt_o25) else np.nan,
            }])[feature_cols]

            dc_map = {'dc_p_h': p_h, 'dc_p_d': p_d, 'dc_p_a': p_a, 'dc_p_o25': p_o25, 'dc_p_u25': p_u25, 'dc_p_btts': p_btts}
            odds_map = {'1': cur_h, 'X': cur_d, '2': cur_a, 'Over 2.5': cur_o25, 'Under 2.5': cur_u25, 'BTTS': np.nan}
            mkt_prob_map = {'1': mkt_h, 'X': mkt_d, '2': mkt_a, 'Over 2.5': mkt_o25, 'Under 2.5': (1.0 - mkt_o25 if pd.notna(mkt_o25) else np.nan), 'BTTS': np.nan}

            market_preds = []
            for m_code, (m_xgb, m_lgb, meta, dc_col) in models.items():
                px, pl, pdc = float(m_xgb.predict_proba(row_x)[:, 1][0]), float(m_lgb.predict_proba(row_x)[:, 1][0]), dc_map[dc_col]
                raw_prob = float(np.clip(meta.predict_proba(np.array([[pdc, px, pl]]))[:, 1][0], 0.02, 0.98))
                mp = mkt_prob_map.get(m_code, np.nan)
                prob = (0.62 * raw_prob + 0.38 * float(mp)) if pd.notna(mp) else raw_prob
                spread = float(np.std([pdc, px, pl]))
                odd_v = odds_map.get(m_code, np.nan)
                edge = round((prob - mp) * 100, 1) if pd.notna(mp) else 0.0
                kelly_pct = 0.0
                if pd.notna(odd_v) and odd_v > 1.05 and edge > 0.0:
                    b = float(odd_v) - 1.0
                    kelly_pct = round(float(np.clip(0.25 * ((b * prob - (1.0 - prob)) / b) * 100.0, 0.0, 5.0)), 1)
                market_preds.append({
                    'market': m_code, 'confidence': round(prob * 100, 1), 'consensus_agreed': spread <= 0.08,
                    'spread': round(spread, 3), 'edge_pct': edge, 'odds': round(float(odd_v), 2) if pd.notna(odd_v) else None, 'kelly_pct': kelly_pct
                })

            anomaly = (drop_h <= -20.0 or drop_a <= -20.0)
            anomaly_note = f"⚠️ هبوط سوق شاذ ({min(drop_h, drop_a)}%) — يُنصح بالحذر" if anomaly else None
            strong_picks = [x for x in market_preds if x['consensus_agreed'] and x['confidence'] >= 55.0 and x['edge_pct'] >= -1.5]
            strong_picks.sort(key=lambda x: (x['confidence'] + max(0.0, x['edge_pct']) * 1.5), reverse=True)
            agreed = sorted([x for x in market_preds if x['consensus_agreed'] and x['confidence'] >= 52.0], key=lambda x: x['confidence'], reverse=True)
            if anomaly:
                best_pick = agreed[0] if agreed else sorted(market_preds, key=lambda x: x['confidence'], reverse=True)[0]
                no_bet = True
            elif strong_picks:
                best_pick = strong_picks[0]; no_bet = False
            elif agreed:
                best_pick = agreed[0]; no_bet = False
            else:
                best_pick = sorted(market_preds, key=lambda x: x['confidence'], reverse=True)[0]; no_bet = True

            best_score = pick_consistent_score(dc_matrix, best_pick['market'], no_bet)
            p1_raw = next(x['confidence'] for x in market_preds if x['market'] == '1')
            px_raw = next(x['confidence'] for x in market_preds if x['market'] == 'X')
            p2_raw = next(x['confidence'] for x in market_preds if x['market'] == '2')
            p_sum = max(1.0, p1_raw + px_raw + p2_raw)
            probs_1x2 = {'1': round(p1_raw / p_sum * 100, 1), 'X': round(px_raw / p_sum * 100, 1), '2': round(p2_raw / p_sum * 100, 1)}
            reeval_note = f"🔄 أُعيد التقييم (المضيف {xi_pct_h}% | الضيف {xi_pct_a}%)" if meta_info['lineup_confirmed'] else None
            if duo_h_note or duo_a_note:
                reeval_note = (reeval_note or "") + f" • {duo_h_note or ''} {duo_a_note or ''}".strip()

            predictions_out.append({
                'match_id': mid, 'league_code': lc, 'league_name': lname, 'kickoff_utc': ev['commence_time'],
                'espn_id': espn_eid, 'espn_slug': espn_slug, 'home_team': h_matched, 'away_team': a_matched,
                'home_logo': find_team_logo(ch), 'away_logo': find_team_logo(ca),
                'no_clear_edge': no_bet, 'anomaly_warning': anomaly, 'anomaly_note': anomaly_note,
                'is_sniper': bool((not no_bet) and (not anomaly) and best_pick['confidence'] >= 60.0 and best_pick['spread'] <= 0.055 and best_pick['edge_pct'] >= 2.0 and not (best_pick['market'] == '1' and u_h) and not (best_pick['market'] == '2' and u_a)),
                'is_vip_consensus': (not no_bet) and best_pick['confidence'] >= 60.0 and best_pick['edge_pct'] >= 1.5,
                'lineup_confirmed': meta_info['lineup_confirmed'], 'reevaluated': meta_info['lineup_confirmed'], 'reeval_note': reeval_note,
                'lineup': {
                    'formation_home': meta_info['form_h'], 'formation_away': meta_info['form_a'],
                    'coach_home': meta_info['coach_h'], 'coach_away': meta_info['coach_a'],
                    'new_coach_home': bool(new_coach_h), 'new_coach_away': bool(new_coach_a),
                    'xi_pct_home': xi_pct_h, 'xi_pct_away': xi_pct_a,
                    'starters_home': meta_info['xi_h_names'], 'starters_away': meta_info['xi_a_names'],
                    'injuries_home': meta_info['inj_h'], 'injuries_away': meta_info['inj_a']
                },
                'best_pick': best_pick, 'probs_1x2': probs_1x2, 'high_confidence_picks': strong_picks or agreed, 'predicted_score': best_score,
                'analytics': {
                    'elo_home': round(ht['elo']), 'elo_away': round(at['elo']),
                    'exp_goals_home': round(exp_h, 2), 'exp_goals_away': round(exp_a, 2),
                    'xg_form_home': round(ht['xg_for_ema'], 2), 'xg_form_away': round(at['xg_for_ema'], 2),
                    'xgot_home': round(ht['xgot_for_ema'], 2), 'xgot_away': round(at['xgot_for_ema'], 2),
                    'xt_home': round(ht['xt_for_ema'], 2), 'xt_away': round(at['xt_for_ema'], 2),
                    'ppda_home': round(ht['ppda_ema'], 1), 'ppda_away': round(at['ppda_ema'], 1),
                    'h_2h_ratio': round(ht['xg_2h_ema'] * 100), 'a_2h_ratio': round(at['xg_2h_ema'] * 100),
                    'travel_km': int(travel_km), 'uefa_fatigue_home': bool(u_h), 'uefa_fatigue_away': bool(u_a),
                    'weather': weather_note, 'asian_line': espn_ah.get((lc, h_matched, a_matched)),
                    'referee': ref_name, 'referee_cards_avg': round(ref_cards, 1), 'stadium': meta_info['stadium'] or espn_venues.get((lc, h_matched, a_matched)),
                    'rest_days_home': int(h_rest), 'rest_days_away': int(a_rest),
                    'odds': {'home': round(cur_h, 2) if pd.notna(cur_h) else None, 'draw': round(cur_d, 2) if pd.notna(cur_d) else None,
                             'away': round(cur_a, 2) if pd.notna(cur_a) else None, 'over25': round(cur_o25, 2) if pd.notna(cur_o25) else None,
                             'drop_home_pct': drop_h, 'drop_away_pct': drop_a}
                }
            })
            if (not no_bet) and best_pick['confidence'] >= 58.0 and best_pick['edge_pct'] >= 0.5 and mid not in existing_hist_ids:
                history_list.append({'match_id': mid, 'league_code': lc, 'league_name': lname, 'kickoff_utc': ev['commence_time'],
                                     'home_team': h_matched, 'away_team': a_matched, 'best_pick': best_pick, 'actual_score': None, 'status': 'PENDING'})
                existing_hist_ids.add(mid)
        except Exception as e:
            print(f"   ⚠️ {ev.get('home_team')}: {e}")

predictions_out.sort(key=lambda x: (int(x['no_clear_edge']), -int(x['lineup_confirmed']), -x['best_pick']['confidence'], x['kickoff_utc']))
history_list = sorted(history_list, key=lambda x: x['kickoff_utc'], reverse=True)[:300]
settled = [h for h in history_list if h['status'] in ('WON', 'LOST')]
won_cnt = sum(1 for h in settled if h['status'] == 'WON')
roi_list = [((h['best_pick'].get('odds') or 1.85) - 1.0) if h['status'] == 'WON' else -1.0 for h in settled]
roi_pct = round((sum(roi_list) / len(roi_list)) * 100, 1) if roi_list else 0.0

stats_out = {
    'updated_at_utc': now_utc.isoformat(), 'total_upcoming': len(predictions_out),
    'vip_high_confidence_count': sum(1 for p in predictions_out if p['is_vip_consensus']),
    'sniper_count': sum(1 for p in predictions_out if p.get('is_sniper')),
    'lineups_confirmed_count': sum(1 for p in predictions_out if p['lineup_confirmed']),
    'verified_picks_total': len(settled), 'verified_picks_won': won_cnt,
    'live_win_rate_pct': round((won_cnt / len(settled)) * 100, 1) if settled else 0.0, 'live_roi_pct': roi_pct
}

with open('predictions.json', 'w', encoding='utf-8') as f: json.dump({'stats': stats_out, 'matches': predictions_out}, f, ensure_ascii=False, indent=2)
with open('history.json', 'w', encoding='utf-8') as f: json.dump(history_list, f, ensure_ascii=False, indent=2)
with open('odds_history.json', 'w', encoding='utf-8') as f: json.dump(odds_hist, f, ensure_ascii=False, indent=2)
with open('odds_cache.json', 'w', encoding='utf-8') as f: json.dump(odds_cache, f, ensure_ascii=False)
with open('pitch_stats_cache.json', 'w', encoding='utf-8') as f: json.dump(pitch_cache, f, ensure_ascii=False)

NTFY_TOPIC = os.environ.get('NTFY_TOPIC', '').strip()
if NTFY_TOPIC:
    ntfy_sent = set(load_json('ntfy_sent.json', []))
    for p_item in predictions_out:
        bp = p_item['best_pick']
        try:
            if p_item['lineup_confirmed'] and f"L_{p_item['match_id']}" not in ntfy_sent:
                msg = f"التشكيلة مؤكدة | {bp['market']} ({bp['confidence']}% | Kelly {bp.get('kelly_pct',0)}%)"
                requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=msg.encode('utf-8'), headers={"Title": f"Lineup: {p_item['home_team']} vs {p_item['away_team']}".encode("ascii","ignore").decode(), "Priority": "high"}, timeout=8)
                ntfy_sent.add(f"L_{p_item['match_id']}")
            elif p_item['is_vip_consensus'] and f"V_{p_item['match_id']}" not in ntfy_sent:
                msg = f"{bp['market']} ({bp['confidence']}% | @{bp.get('odds') or '-'} | Kelly {bp.get('kelly_pct',0)}%)"
                requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=msg.encode('utf-8'), headers={"Title": f"VIP: {p_item['home_team']} vs {p_item['away_team']}".encode("ascii","ignore").decode()}, timeout=8)
                ntfy_sent.add(f"V_{p_item['match_id']}")
        except Exception: pass
    with open('ntfy_sent.json', 'w', encoding='utf-8') as f: json.dump(list(ntfy_sent)[-400:], f)

print(f"   -> NTFY active: {bool(NTFY_TOPIC)}")
print(f"✅ v8.1 جاهز! مباريات: {len(predictions_out)} | تشكيلات: {stats_out['lineups_confirmed_count']} | ROI: {roi_pct}%")
