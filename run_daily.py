import os
import json
import difflib
import unicodedata
import warnings
from collections import deque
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

SEASONS = ['2324', '2425', '2526', '2627']
LEAGUES = {
    'E0':  ('Premier League',       'soccer_epl',                    'eng.1'),
    'E1':  ('Championship',         'soccer_efl_champ',              'eng.2'),
    'SP1': ('La Liga',              'soccer_spain_la_liga',          'esp.1'),
    'D1':  ('Bundesliga',           'soccer_germany_bundesliga',     'ger.1'),
    'I1':  ('Serie A',              'soccer_italy_serie_a',          'ita.1'),
    'F1':  ('Ligue 1',              'soccer_france_ligue_one',       'fra.1'),
    'N1':  ('Eredivisie',           'soccer_netherlands_eredivisie', 'ned.1'),
    'P1':  ('Liga Portugal',        'soccer_portugal_primeira_liga', 'por.1'),
    'B1':  ('Belgian Pro League',   'soccer_belgium_first_div',      'bel.1'),
    'T1':  ('Turkish Super Lig',    'soccer_turkey_super_league',    'tur.1'),
    'SC0': ('Scottish Premiership', 'soccer_spl',                    'sco.1'),
    'G1':  ('Greece Super League',  'soccer_greece_super_league',    'gre.1'),
}
TOP_TOTALS_LEAGUES = {'E0', 'SP1', 'D1', 'I1', 'F1'}

TEAM_ALIAS = {
    'man united': 'manchester united', 'man city': 'manchester city',
    "nott m forest": 'nottingham forest', 'nottingham': 'nottingham forest',
    'wolves': 'wolverhampton wanderers', 'spurs': 'tottenham hotspur',
    'tottenham': 'tottenham hotspur', 'newcastle': 'newcastle united',
    'west ham': 'west ham united', 'brighton': 'brighton and hove albion',
    'leicester': 'leicester city', 'ipswich': 'ipswich town',
    'sheff united': 'sheffield united', 'sheff wed': 'sheffield wednesday',
    'west brom': 'west bromwich albion', 'qpr': 'queens park rangers',
    'ath madrid': 'atletico madrid', 'ath bilbao': 'athletic bilbao',
    'betis': 'real betis', 'sociedad': 'real sociedad', 'celta': 'celta vigo',
    'espanol': 'espanyol', 'vallecano': 'rayo vallecano',
    'bayern munich': 'bayern munich', 'dortmund': 'borussia dortmund',
    'leverkusen': 'bayer leverkusen', "m gladbach": 'borussia monchengladbach',
    'ein frankfurt': 'eintracht frankfurt', 'rb leipzig': 'rb leipzig',
    'inter': 'inter milan', 'milan': 'ac milan',
    'paris sg': 'paris saint germain', 'st etienne': 'saint etienne',
    'az alkmaar': 'az', 'psv eindhoven': 'psv', 'fc porto': 'porto',
    'sporting cp': 'sporting lisbon', 'sp lisbon': 'sporting lisbon',
    'club brugge': 'brugge', 'standard': 'standard liege',
    'galatasaray': 'galatasaray', 'fenerbahce': 'fenerbahce', 'besiktas': 'besiktas',
    'olympiakos': 'olympiacos', 'paok': 'paok salonika', 'aek': 'aek athens'
}

def clean_str(s):
    if not isinstance(s, str): return ""
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('ascii').lower().strip()
    for ch in ['.', '-', "'", '_']: s = s.replace(ch, ' ')
    tokens = [w for w in s.split() if w not in {'fc', 'cf', 'sc', 'ac', 'afc', 'ssc', 'sv', 'vfb', '1', '04', '05'}]
    joined = ' '.join(tokens)
    return TEAM_ALIAS.get(joined, joined)

def dixon_coles_probs(exp_h, exp_a, rho=-0.08, max_g=7):
    exp_h, exp_a = float(np.clip(exp_h, 0.2, 4.5)), float(np.clip(exp_a, 0.2, 4.5))
    m = np.outer([poisson.pmf(i, exp_h) for i in range(max_g)], [poisson.pmf(j, exp_a) for j in range(max_g)])
    m[0, 0] *= max(1e-4, 1 - exp_h * exp_a * rho)
    m[0, 1] *= max(1e-4, 1 + exp_h * rho)
    m[1, 0] *= max(1e-4, 1 + exp_a * rho)
    m[1, 1] *= max(1e-4, 1 - rho)
    m /= m.sum()
    p_h, p_d, p_a = float(np.sum(np.tril(m, -1))), float(np.sum(np.diag(m))), float(np.sum(np.triu(m, 1)))
    p_o15 = float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i + j >= 2))
    p_o25 = float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i + j >= 3))
    p_btts = float(sum(m[i, j] for i in range(1, max_g) for j in range(1, max_g)))
    sc = np.unravel_index(np.argmax(m), m.shape)
    return p_h, p_d, p_a, p_o15, p_o25, p_btts, f"{sc[0]} - {sc[1]}"

def extract_sharp_probs(row):
    for cols in [('PSH', 'PSD', 'PSA'), ('AvgH', 'AvgD', 'AvgA'), ('B365H', 'B365D', 'B365A')]:
        h, d, a = row.get(cols[0]), row.get(cols[1]), row.get(cols[2])
        if pd.notna(h) and pd.notna(d) and pd.notna(a) and h > 1.0 and d > 1.0 and a > 1.0:
            inv = np.array([1/h, 1/d, 1/a]); p = inv / inv.sum()
            return float(p[0]), float(p[1]), float(p[2])
    return np.nan, np.nan, np.nan

def extract_over25_prob(row):
    for cols in [('P>2.5', 'P<2.5'), ('B365>2.5', 'B365<2.5')]:
        o, u = row.get(cols[0]), row.get(cols[1])
        if pd.notna(o) and pd.notna(u) and o > 1.0 and u > 1.0:
            inv = np.array([1/o, 1/u]); return float((inv / inv.sum())[0])
    return np.nan

print("1. سحب أحدث النتائج لـ 12 دوري...")
frames = []
cols_keep = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HS', 'AS', 'HST', 'AST', 'HC', 'AC',
             'HY', 'AY', 'HR', 'AR', 'B365H', 'B365D', 'B365A', 'PSH', 'PSD', 'PSA',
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
raw_df['Home_xG'] = 0.25 * raw_df['HST'].fillna(raw_df['FTHG'] * 2.2) + 0.05 * raw_df['HS'].fillna(11) + 0.03 * raw_df['HC'].fillna(5)
raw_df['Away_xG'] = 0.25 * raw_df['AST'].fillna(raw_df['FTAG'] * 2.2) + 0.05 * raw_df['AS'].fillna(9) + 0.03 * raw_df['AC'].fillna(4)

league_avg, teams, league_teams = {}, {}, {lc: set() for lc in LEAGUES}
def get_team(name, season):
    if name not in teams:
        teams[name] = {
            'elo': 1500.0, 'att_h': 1.0, 'def_h': 1.0, 'att_a': 1.0, 'def_a': 1.0,
            'xg_for_ema': 1.35, 'xg_ag_ema': 1.35, 'g_for_ema': 1.35, 'g_ag_ema': 1.35,
            'sot_ema': 4.5, 'corners_ema': 5.0, 'cards_ema': 2.0, 'opp_adj_ema': 0.0,
            'last5_pts': deque(maxlen=5), 'dates': deque(maxlen=15),
            'last_season': season, 'season_pts': 0, 'season_games': 0, 'total_games': 0
        }
    t = teams[name]
    if t['last_season'] != season:
        t['elo'] = 0.75 * t['elo'] + 0.25 * 1500.0
        for k in ['att_h', 'def_h', 'att_a', 'def_a']: t[k] = 0.75 * t[k] + 0.25 * 1.0
        t['last_season'], t['season_pts'], t['season_games'] = season, 0, 0
    return t

alpha_ema, lr_strength, feature_rows = 0.22, 0.08, []
LEAGUE_IDS = {c: i for i, c in enumerate(sorted(LEAGUES.keys()))}

for _, row in raw_df.iterrows():
    lc, season, date = row['LeagueCode'], row['Season'], row['Date']
    h_name, a_name = row['HomeTeam'], row['AwayTeam']
    league_teams[lc].add(h_name); league_teams[lc].add(a_name)
    if lc not in league_avg: league_avg[lc] = [1.50, 1.20]
    lg_h, lg_a = league_avg[lc]
    ht, at = get_team(h_name, season), get_team(a_name, season)

    h_rest = min(14, (date - ht['dates'][-1]).days) if ht['dates'] else 7
    a_rest = min(14, (date - at['dates'][-1]).days) if at['dates'] else 7
    h_14d = sum(1 for d in ht['dates'] if (date - d).days <= 14)
    a_14d = sum(1 for d in at['dates'] if (date - d).days <= 14)
    h_ppg5 = float(np.mean(ht['last5_pts'])) if ht['last5_pts'] else 1.35
    a_ppg5 = float(np.mean(at['last5_pts'])) if at['last5_pts'] else 1.35
    h_sppg = ht['season_pts'] / ht['season_games'] if ht['season_games'] > 0 else 1.35
    a_sppg = at['season_pts'] / at['season_games'] if at['season_games'] > 0 else 1.35

    exp_h, exp_a = ht['att_h'] * at['def_a'] * lg_h, at['att_a'] * ht['def_h'] * lg_a
    p_h, p_d, p_a, p_o15, p_o25, p_btts, _ = dixon_coles_probs(exp_h, exp_a)
    mkt_h, mkt_d, mkt_a = extract_sharp_probs(row)
    mkt_o25 = extract_over25_prob(row)
    hg, ag = int(row['FTHG']), int(row['FTAG'])

    feature_rows.append({
        'league_id': LEAGUE_IDS[lc], 'h_games': ht['total_games'], 'a_games': at['total_games'],
        'elo_h': ht['elo'], 'elo_a': at['elo'], 'elo_diff': ht['elo'] - at['elo'],
        'att_h': ht['att_h'], 'def_h': ht['def_h'], 'att_a': ht['att_a'], 'def_a': at['def_a'],
        'matchup_h': ht['att_h'] * at['def_a'], 'matchup_a': at['att_a'] * ht['def_h'],
        'h_xg_ema': ht['xg_for_ema'], 'h_xga_ema': ht['xg_ag_ema'], 'a_xg_ema': at['xg_for_ema'], 'a_xga_ema': at['xg_ag_ema'],
        'h_g_ema': ht['g_for_ema'], 'h_ga_ema': ht['g_ag_ema'], 'a_g_ema': at['g_for_ema'], 'a_ga_ema': at['g_ag_ema'],
        'h_sot_ema': ht['sot_ema'], 'a_sot_ema': at['sot_ema'], 'h_corners_ema': ht['corners_ema'], 'a_corners_ema': at['corners_ema'],
        'h_cards_ema': ht['cards_ema'], 'a_cards_ema': at['cards_ema'], 'h_opp_adj': ht['opp_adj_ema'], 'a_opp_adj': at['opp_adj_ema'],
        'h_rest': h_rest, 'a_rest': a_rest, 'rest_diff': h_rest - a_rest, 'h_14d': h_14d, 'a_14d': a_14d,
        'h_ppg5': h_ppg5, 'a_ppg5': a_ppg5, 'h_sppg': h_sppg, 'a_sppg': a_sppg, 'sppg_diff': h_sppg - a_sppg,
        'dc_exp_h': exp_h, 'dc_exp_a': exp_a, 'exp_total_goals': exp_h + exp_a,
        'dc_p_h': p_h, 'dc_p_d': p_d, 'dc_p_a': p_a, 'dc_p_1x': p_h + p_d, 'dc_p_x2': p_a + p_d,
        'dc_p_o15': p_o15, 'dc_p_o25': p_o25, 'dc_p_btts': p_btts,
        'mkt_p_h': mkt_h, 'mkt_p_d': mkt_d, 'mkt_p_a': mkt_a, 'mkt_p_o25': mkt_o25,
        'edge_dc_mkt_h': p_h - mkt_h if pd.notna(mkt_h) else np.nan,
        'edge_dc_mkt_a': p_a - mkt_a if pd.notna(mkt_a) else np.nan,
        'edge_dc_mkt_o25': p_o25 - mkt_o25 if pd.notna(mkt_o25) else np.nan,
        'y_home': 1 if hg > ag else 0, 'y_away': 1 if ag > hg else 0, 'y_1x': 1 if hg >= ag else 0, 'y_x2': 1 if ag >= hg else 0,
        'y_o15': 1 if (hg + ag) >= 2 else 0, 'y_o25': 1 if (hg + ag) >= 3 else 0, 'y_btts': 1 if (hg > 0 and ag > 0) else 0, 'y_u35': 1 if (hg + ag) <= 3 else 0,
    })

    h_xg, a_xg = float(row['Home_xG']), float(row['Away_xG'])
    perf_h, perf_a = 0.35 * hg + 0.65 * h_xg, 0.35 * ag + 0.65 * a_xg
    exp_elo_h = 1.0 / (1.0 + 10 ** ((at['elo'] - (ht['elo'] + 65)) / 400.0))
    blended = 0.6 * (1.0 if hg > ag else (0.5 if hg == ag else 0.0)) + 0.4 * (1.0 / (1.0 + np.exp(-1.2 * (h_xg - a_xg))))
    ht['elo'] += 24.0 * (blended - exp_elo_h); at['elo'] += 24.0 * ((1.0 - blended) - (1.0 - exp_elo_h))

    err_h = np.clip((perf_h - exp_h) / max(exp_h, 0.5), -0.8, 1.5)
    err_a = np.clip((perf_a - exp_a) / max(exp_a, 0.5), -0.8, 1.5)
    ht['att_h'] = np.clip(ht['att_h'] * (1 + lr_strength * err_h), 0.4, 2.5); at['def_a'] = np.clip(at['def_a'] * (1 + lr_strength * err_h), 0.4, 2.5)
    at['att_a'] = np.clip(at['att_a'] * (1 + lr_strength * err_a), 0.4, 2.5); ht['def_h'] = np.clip(ht['def_h'] * (1 + lr_strength * err_a), 0.4, 2.5)
    league_avg[lc][0] = 0.99 * lg_h + 0.01 * hg; league_avg[lc][1] = 0.99 * lg_a + 0.01 * ag

    ht['xg_for_ema'] = (1 - alpha_ema) * ht['xg_for_ema'] + alpha_ema * h_xg; ht['xg_ag_ema'] = (1 - alpha_ema) * ht['xg_ag_ema'] + alpha_ema * a_xg
    at['xg_for_ema'] = (1 - alpha_ema) * at['xg_for_ema'] + alpha_ema * a_xg; at['xg_ag_ema'] = (1 - alpha_ema) * at['xg_ag_ema'] + alpha_ema * h_xg
    ht['g_for_ema'] = (1 - alpha_ema) * ht['g_for_ema'] + alpha_ema * hg; ht['g_ag_ema'] = (1 - alpha_ema) * ht['g_ag_ema'] + alpha_ema * ag
    at['g_for_ema'] = (1 - alpha_ema) * at['g_for_ema'] + alpha_ema * ag; at['g_ag_ema'] = (1 - alpha_ema) * at['g_ag_ema'] + alpha_ema * hg
    ht['opp_adj_ema'] = (1 - alpha_ema) * ht['opp_adj_ema'] + alpha_ema * ((perf_h - exp_h) - (perf_a - exp_a))
    at['opp_adj_ema'] = (1 - alpha_ema) * at['opp_adj_ema'] + alpha_ema * ((perf_a - exp_a) - (perf_h - exp_h))
    if pd.notna(row.get('HST')): ht['sot_ema'] = (1 - alpha_ema) * ht['sot_ema'] + alpha_ema * float(row['HST'])
    if pd.notna(row.get('AST')): at['sot_ema'] = (1 - alpha_ema) * at['sot_ema'] + alpha_ema * float(row['AST'])
    if pd.notna(row.get('HC')): ht['corners_ema'] = (1 - alpha_ema) * ht['corners_ema'] + alpha_ema * float(row['HC'])
    if pd.notna(row.get('AC')): at['corners_ema'] = (1 - alpha_ema) * at['corners_ema'] + alpha_ema * float(row['AC'])
    if pd.notna(row.get('HY')): ht['cards_ema'] = (1 - alpha_ema) * ht['cards_ema'] + alpha_ema * (float(row['HY']) + 2.0 * (float(row['HR']) if pd.notna(row.get('HR')) else 0.0))
    if pd.notna(row.get('AY')): at['cards_ema'] = (1 - alpha_ema) * at['cards_ema'] + alpha_ema * (float(row['AY']) + 2.0 * (float(row['AR']) if pd.notna(row.get('AR')) else 0.0))

    hp, ap = (3 if hg > ag else (1 if hg == ag else 0)), (3 if ag > hg else (1 if hg == ag else 0))
    ht['last5_pts'].append(hp); at['last5_pts'].append(ap)
    ht['season_pts'] += hp; at['season_pts'] += ap; ht['season_games'] += 1; at['season_games'] += 1
    ht['total_games'] += 1; at['total_games'] += 1; ht['dates'].append(date); at['dates'].append(date)

feat_df = pd.DataFrame(feature_rows)
feat_df = feat_df[(feat_df['h_games'] >= 5) & (feat_df['a_games'] >= 5)].reset_index(drop=True)

feature_cols = [
    'league_id', 'elo_h', 'elo_a', 'elo_diff', 'att_h', 'def_h', 'att_a', 'def_a', 'matchup_h', 'matchup_a',
    'h_xg_ema', 'h_xga_ema', 'a_xg_ema', 'a_xga_ema', 'h_g_ema', 'h_ga_ema', 'a_g_ema', 'a_ga_ema',
    'h_sot_ema', 'a_sot_ema', 'h_corners_ema', 'a_corners_ema', 'h_cards_ema', 'a_cards_ema',
    'h_opp_adj', 'a_opp_adj', 'h_rest', 'a_rest', 'rest_diff', 'h_14d', 'a_14d',
    'h_ppg5', 'a_ppg5', 'h_sppg', 'a_sppg', 'sppg_diff', 'dc_exp_h', 'dc_exp_a', 'exp_total_goals',
    'dc_p_h', 'dc_p_d', 'dc_p_a', 'dc_p_1x', 'dc_p_x2', 'dc_p_o15', 'dc_p_o25', 'dc_p_btts',
    'mkt_p_h', 'mkt_p_d', 'mkt_p_a', 'mkt_p_o25', 'edge_dc_mkt_h', 'edge_dc_mkt_a', 'edge_dc_mkt_o25'
]
MARKETS = {
    '1': ('y_home', 'dc_p_h'), '2': ('y_away', 'dc_p_a'), '1X': ('y_1x', 'dc_p_1x'), 'X2': ('y_x2', 'dc_p_x2'),
    'Over 1.5': ('y_o15', 'dc_p_o15'), 'Over 2.5': ('y_o25', 'dc_p_o25'), 'BTTS': ('y_btts', 'dc_p_btts'), 'Under 3.5': ('y_u35', 'dc_p_o25'),
}

split_idx = int(len(feat_df) * 0.85)
tr_df, cal_df = feat_df.iloc[:split_idx], feat_df.iloc[split_idx:]

print("2. تدريب المحرك الثلاثي...")
models = {}
for m_code, (y_col, dc_col) in MARKETS.items():
    m_xgb = xgb.XGBClassifier(n_estimators=280, max_depth=3, min_child_weight=15, learning_rate=0.025, subsample=0.8, colsample_bytree=0.75, reg_lambda=3.0, eval_metric='logloss', random_state=42, n_jobs=-1).fit(tr_df[feature_cols], tr_df[y_col])
    m_lgb = lgb.LGBMClassifier(n_estimators=280, num_leaves=10, max_depth=3, min_child_samples=35, learning_rate=0.025, subsample=0.8, colsample_bytree=0.75, reg_lambda=3.0, random_state=42, verbose=-1, n_jobs=-1).fit(tr_df[feature_cols], tr_df[y_col])
    dc_cal = (1.0 - cal_df[dc_col].values) if m_code == 'Under 3.5' else cal_df[dc_col].values
    meta_X = np.column_stack([dc_cal, m_xgb.predict_proba(cal_df[feature_cols])[:, 1], m_lgb.predict_proba(cal_df[feature_cols])[:, 1]])
    meta = CalibratedClassifierCV(LogisticRegression(C=1.0), method='sigmoid', cv=5).fit(meta_X, cal_df[y_col])
    models[m_code] = (m_xgb, m_lgb, meta, dc_col)

def match_team_name(api_name, league_code):
    known = list(league_teams.get(league_code, []))
    if not known: return None
    norm_api, norm_map = clean_str(api_name), {clean_str(k): k for k in known}
    if norm_api in norm_map: return norm_map[norm_api]
    close = difflib.get_close_matches(norm_api, list(norm_map.keys()), n=1, cutoff=0.52)
    return norm_map[close[0]] if close else None

def load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f: return json.load(f)
        except Exception: pass
    return default

odds_hist = load_json('odds_history.json', {})
odds_cache = load_json('odds_cache.json', {'last_fetch_utc': None, 'events_by_league': {}})
history_list = load_json('history.json', [])
now_utc = datetime.now(timezone.utc)

print("3. فحص النتائج الفورية وجدول ESPN...")
espn_finished, espn_upcoming = {}, {}
d_start, d_end = (now_utc - timedelta(days=2)).strftime('%Y%m%d'), (now_utc + timedelta(days=4)).strftime('%Y%m%d')
for lc, (_, _, espn_slug) in LEAGUES.items():
    try:
        r = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slug}/scoreboard", params={'dates': f"{d_start}-{d_end}"}, timeout=15)
        if r.status_code != 200: continue
        for ev in r.json().get('events', []):
            comps = (ev.get('competitions') or [{}])[0].get('competitors', [])
            if len(comps) != 2: continue
            hc = next((c for c in comps if c.get('homeAway') == 'home'), comps[0])
            ac = next((c for c in comps if c.get('homeAway') == 'away'), comps[1])
            hm, am = match_team_name(hc.get('team', {}).get('displayName', ''), lc), match_team_name(ac.get('team', {}).get('displayName', ''), lc)
            if not hm or not am: continue
            state = ev.get('status', {}).get('type', {}).get('state', '')
            if state == 'post':
                try: espn_finished[(lc, hm, am)] = (int(hc['score']), int(ac['score']))
                except Exception: pass
            elif state in ('pre', 'in'):
                espn_upcoming[(lc, hm, am)] = ev.get('id')
    except Exception: pass

raw_lookup = {(r['LeagueCode'], r['HomeTeam'], r['AwayTeam'], r['Date'].strftime('%Y-%m-%d')): (int(r['FTHG']), int(r['FTAG'])) for _, r in raw_df.tail(550).iterrows()}
def check_pick_won(pick_code, hg, ag):
    return {'1': hg > ag, '2': ag > hg, '1X': hg >= ag, 'X2': ag >= hg, 'Over 1.5': (hg + ag) >= 2, 'Over 2.5': (hg + ag) >= 3, 'BTTS': (hg > 0 and ag > 0), 'Under 3.5': (hg + ag) <= 3}.get(pick_code)

for item in history_list:
    if item.get('status') == 'PENDING':
        lc, hm, am = item['league_code'], item['home_team'], item['away_team']
        sp = espn_finished.get((lc, hm, am))
        if not sp:
            m_date = pd.to_datetime(item['kickoff_utc']).tz_localize(None)
            for delta in [0, -1, 1]:
                k = (lc, hm, am, (m_date + timedelta(days=delta)).strftime('%Y-%m-%d'))
                if k in raw_lookup: sp = raw_lookup[k]; break
        if sp:
            item['actual_score'] = f"{sp[0]} - {sp[1]}"
            item['status'] = 'WON' if check_pick_won(item['best_pick']['market'], sp[0], sp[1]) else 'LOST'

need_odds_refresh = True
if odds_cache.get('last_fetch_utc') and odds_cache.get('events_by_league'):
    try:
        last_dt = datetime.fromisoformat(odds_cache['last_fetch_utc'])
        if last_dt.tzinfo is None: last_dt = last_dt.replace(tzinfo=timezone.utc)
        if (now_utc - last_dt) < timedelta(hours=18):
            need_odds_refresh = False
            print("4. استخدام كاش الأودس المحفوظ (0 استهلاك رصيد)")
    except Exception: pass

remaining_credits = odds_cache.get('remaining_credits', 500)
if need_odds_refresh and ODDS_API_KEY:
    print("4. سحب الأسعار الحية من The Odds API...")
    new_cache = {}
    for lc, (lname, sport_key, _) in LEAGUES.items():
        mk = 'h2h,totals' if (lc in TOP_TOTALS_LEAGUES and remaining_credits > 180) else 'h2h'
        try:
            resp = requests.get(f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/", params={'apiKey': ODDS_API_KEY, 'regions': 'eu', 'markets': mk, 'oddsFormat': 'decimal'}, timeout=20)
            if 'x-requests-remaining' in resp.headers: remaining_credits = int(float(resp.headers['x-requests-remaining']))
            new_cache[lc] = resp.json() if resp.status_code == 200 else odds_cache.get('events_by_league', {}).get(lc, [])
        except Exception:
            new_cache[lc] = odds_cache.get('events_by_league', {}).get(lc, [])
    odds_cache = {'last_fetch_utc': now_utc.isoformat(), 'remaining_credits': remaining_credits, 'events_by_league': new_cache}

def fetch_espn_lineup_and_injuries(espn_slug, event_id):
    info = {'lineup_confirmed': False, 'form_h': None, 'form_a': None, 'inj_h': 0, 'inj_a': 0}
    if not event_id: return info
    try:
        r = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slug}/summary", params={'event': event_id}, timeout=12)
        if r.status_code != 200: return info
        data = r.json()
        rosters = data.get('rosters') or []
        cnt_h = cnt_a = 0
        for idx_r, rost in enumerate(rosters[:2]):
            side = rost.get('homeAway') or ('home' if idx_r == 0 else 'away')
            starters = [p for p in (rost.get('roster') or []) if p.get('starter')]
            if side == 'home': cnt_h, info['form_h'] = len(starters), rost.get('formation')
            else: cnt_a, info['form_a'] = len(starters), rost.get('formation')
        if cnt_h >= 11 and cnt_a >= 11: info['lineup_confirmed'] = True
        injs = data.get('injuries') or []
        if len(injs) >= 2:
            info['inj_h'], info['inj_a'] = len(injs[0].get('injuries') or []), len(injs[1].get('injuries') or [])
    except Exception: pass
    return info

predictions_out, horizon_utc = [], now_utc + timedelta(days=5)
existing_hist_ids = {h['match_id'] for h in history_list}

for lc, (lname, _, espn_slug) in LEAGUES.items():
    for ev in odds_cache.get('events_by_league', {}).get(lc, []):
        try:
            kickoff = datetime.fromisoformat(ev['commence_time'].replace('Z', '+00:00'))
            if not (now_utc - timedelta(minutes=20) <= kickoff <= horizon_utc): continue
            h_matched, a_matched = match_team_name(ev['home_team'], lc), match_team_name(ev['away_team'], lc)
            if not h_matched or not a_matched: continue

            ht, at = teams[h_matched], teams[a_matched]
            lg_h, lg_a = league_avg[lc]
            espn_eid = espn_upcoming.get((lc, h_matched, a_matched))
            lineup_info = {'lineup_confirmed': False, 'form_h': None, 'form_a': None, 'inj_h': 0, 'inj_a': 0}
            if espn_eid and (kickoff - now_utc) <= timedelta(hours=4):
                lineup_info = fetch_espn_lineup_and_injuries(espn_slug, espn_eid)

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
                                if o['name'] == 'Over':
                                    o25_l.append(o['price'])
                                    if is_pin: pin_o25 = o['price']
                                elif o['name'] == 'Under':
                                    u25_l.append(o['price'])
                                    if is_pin: pin_u25 = o['price']

            cur_h = pin_h or (float(np.mean(h_ol)) if h_ol else np.nan)
            cur_d = pin_d or (float(np.mean(d_ol)) if d_ol else np.nan)
            cur_a = pin_a or (float(np.mean(a_ol)) if a_ol else np.nan)
            cur_o25 = pin_o25 or (float(np.mean(o25_l)) if o25_l else np.nan)
            cur_u25 = pin_u25 or (float(np.mean(u25_l)) if u25_l else np.nan)

            mid = ev['id']
            if mid not in odds_hist and pd.notna(cur_h) and pd.notna(cur_a):
                odds_hist[mid] = {'open_h': cur_h, 'open_d': cur_d, 'open_a': cur_a, 'first_seen': now_utc.isoformat()}
            open_h, open_a = odds_hist.get(mid, {}).get('open_h'), odds_hist.get(mid, {}).get('open_a')
            drop_h = round(((cur_h - open_h) / open_h) * 100, 1) if open_h and pd.notna(cur_h) else 0.0
            drop_a = round(((cur_a - open_a) / open_a) * 100, 1) if open_a and pd.notna(cur_a) else 0.0

            mkt_h = mkt_d = mkt_a = mkt_o25 = np.nan
            if pd.notna(cur_h) and pd.notna(cur_d) and pd.notna(cur_a):
                inv = np.array([1/cur_h, 1/cur_d, 1/cur_a]); pm = inv / inv.sum()
                mkt_h, mkt_d, mkt_a = float(pm[0]), float(pm[1]), float(pm[2])
            if pd.notna(cur_o25) and pd.notna(cur_u25):
                inv2 = np.array([1/cur_o25, 1/cur_u25]); mkt_o25 = float((inv2 / inv2.sum())[0])

            naive_ko = pd.Timestamp(kickoff).tz_localize(None).normalize()
            h_rest = min(14, (naive_ko - ht['dates'][-1]).days) if ht['dates'] else 7
            a_rest = min(14, (naive_ko - at['dates'][-1]).days) if at['dates'] else 7
            h_14d = sum(1 for d in ht['dates'] if (naive_ko - d).days <= 14)
            a_14d = sum(1 for d in at['dates'] if (naive_ko - d).days <= 14)
            h_ppg5 = float(np.mean(ht['last5_pts'])) if ht['last5_pts'] else 1.35
            a_ppg5 = float(np.mean(at['last5_pts'])) if at['last5_pts'] else 1.35
            h_sppg = ht['season_pts'] / ht['season_games'] if ht['season_games'] > 0 else 1.35
            a_sppg = at['season_pts'] / at['season_games'] if at['season_games'] > 0 else 1.35

            exp_h = ht['att_h'] * at['def_a'] * lg_h * np.clip(1.0 - 0.02 * max(0, lineup_info['inj_h'] - 2), 0.90, 1.0)
            exp_a = at['att_a'] * ht['def_h'] * lg_a * np.clip(1.0 - 0.02 * max(0, lineup_info['inj_a'] - 2), 0.90, 1.0)
            p_h, p_d, p_a, p_o15, p_o25, p_btts, best_score = dixon_coles_probs(exp_h, exp_a)

            row_x = pd.DataFrame([{
                'league_id': LEAGUE_IDS[lc], 'elo_h': ht['elo'], 'elo_a': at['elo'], 'elo_diff': ht['elo'] - at['elo'],
                'att_h': ht['att_h'], 'def_h': ht['def_h'], 'att_a': ht['att_a'], 'def_a': at['def_a'],
                'matchup_h': ht['att_h'] * at['def_a'], 'matchup_a': at['att_a'] * ht['def_h'],
                'h_xg_ema': ht['xg_for_ema'], 'h_xga_ema': ht['xg_ag_ema'], 'a_xg_ema': at['xg_for_ema'], 'a_xga_ema': at['xg_ag_ema'],
                'h_g_ema': ht['g_for_ema'], 'h_ga_ema': ht['g_ag_ema'], 'a_g_ema': at['g_for_ema'], 'a_ga_ema': at['g_ag_ema'],
                'h_sot_ema': ht['sot_ema'], 'a_sot_ema': at['sot_ema'], 'h_corners_ema': ht['corners_ema'], 'a_corners_ema': at['corners_ema'],
                'h_cards_ema': ht['cards_ema'], 'a_cards_ema': at['cards_ema'], 'h_opp_adj': ht['opp_adj_ema'], 'a_opp_adj': at['opp_adj_ema'],
                'h_rest': h_rest, 'a_rest': a_rest, 'rest_diff': h_rest - a_rest, 'h_14d': h_14d, 'a_14d': a_14d,
                'h_ppg5': h_ppg5, 'a_ppg5': a_ppg5, 'h_sppg': h_sppg, 'a_sppg': a_sppg, 'sppg_diff': h_sppg - a_sppg,
                'dc_exp_h': exp_h, 'dc_exp_a': exp_a, 'exp_total_goals': exp_h + exp_a,
                'dc_p_h': p_h, 'dc_p_d': p_d, 'dc_p_a': p_a, 'dc_p_1x': p_h + p_d, 'dc_p_x2': p_a + p_d,
                'dc_p_o15': p_o15, 'dc_p_o25': p_o25, 'dc_p_btts': p_btts,
                'mkt_p_h': mkt_h, 'mkt_p_d': mkt_d, 'mkt_p_a': mkt_a, 'mkt_p_o25': mkt_o25,
                'edge_dc_mkt_h': p_h - mkt_h if pd.notna(mkt_h) else np.nan,
                'edge_dc_mkt_a': p_a - mkt_a if pd.notna(mkt_a) else np.nan,
                'edge_dc_mkt_o25': p_o25 - mkt_o25 if pd.notna(mkt_o25) else np.nan,
            }])[feature_cols]

            market_preds = []
            dc_map = {'dc_p_h': p_h, 'dc_p_a': p_a, 'dc_p_1x': p_h + p_d, 'dc_p_x2': p_a + p_d, 'dc_p_o15': p_o15, 'dc_p_o25': p_o25, 'dc_p_btts': p_btts}
            for m_code, (m_xgb, m_lgb, meta, dc_col) in models.items():
                px, pl = float(m_xgb.predict_proba(row_x)[:, 1][0]), float(m_lgb.predict_proba(row_x)[:, 1][0])
                pdc = (1.0 - dc_map[dc_col]) if m_code == 'Under 3.5' else dc_map[dc_col]
                prob = float(np.clip(meta.predict_proba(np.array([[pdc, px, pl]]))[:, 1][0], 0.02, 0.98))
                spread = float(np.std([px, pl] if m_code == 'Under 3.5' else [pdc, px, pl]))
                market_preds.append({'market': m_code, 'confidence': round(prob * 100, 1), 'consensus_agreed': spread <= 0.08, 'spread': round(spread, 3)})

            agreed = sorted([x for x in market_preds if x['consensus_agreed'] and x['confidence'] >= 70.0], key=lambda x: x['confidence'], reverse=True)
            best_pick = agreed[0] if agreed else sorted(market_preds, key=lambda x: x['confidence'], reverse=True)[0]

            predictions_out.append({
                'match_id': mid, 'league_code': lc, 'league_name': lname, 'kickoff_utc': ev['commence_time'],
                'home_team': h_matched, 'away_team': a_matched,
                'is_vip_consensus': len(agreed) > 0 and best_pick['confidence'] >= 78.0,
                'lineup_confirmed': lineup_info['lineup_confirmed'],
                'lineup': {'formation_home': lineup_info['form_h'], 'formation_away': lineup_info['form_a'], 'injuries_home': lineup_info['inj_h'], 'injuries_away': lineup_info['inj_a']},
                'best_pick': best_pick, 'high_confidence_picks': agreed, 'predicted_score': best_score,
                'analytics': {
                    'elo_home': round(ht['elo']), 'elo_away': round(at['elo']),
                    'exp_goals_home': round(exp_h, 2), 'exp_goals_away': round(exp_a, 2),
                    'xg_form_home': round(ht['xg_for_ema'], 2), 'xg_form_away': round(at['xg_for_ema'], 2),
                    'rest_days_home': int(h_rest), 'rest_days_away': int(a_rest),
                    'odds': {'home': round(cur_h, 2) if pd.notna(cur_h) else None, 'draw': round(cur_d, 2) if pd.notna(cur_d) else None,
                             'away': round(cur_a, 2) if pd.notna(cur_a) else None, 'over25': round(cur_o25, 2) if pd.notna(cur_o25) else None,
                             'drop_home_pct': drop_h, 'drop_away_pct': drop_a}
                }
            })
            if best_pick['consensus_agreed'] and best_pick['confidence'] >= 74.0 and mid not in existing_hist_ids:
                history_list.append({'match_id': mid, 'league_code': lc, 'league_name': lname, 'kickoff_utc': ev['commence_time'],
                                     'home_team': h_matched, 'away_team': a_matched, 'best_pick': best_pick, 'actual_score': None, 'status': 'PENDING'})
                existing_hist_ids.add(mid)
        except Exception as e:
            print(f"   ⚠️ {ev.get('home_team')}: {e}")

predictions_out.sort(key=lambda x: (-int(x['lineup_confirmed']), -x['best_pick']['confidence'], x['kickoff_utc']))
history_list = sorted(history_list, key=lambda x: x['kickoff_utc'], reverse=True)[:300]
settled = [h for h in history_list if h['status'] in ('WON', 'LOST')]
won_cnt = sum(1 for h in settled if h['status'] == 'WON')
stats_out = {
    'updated_at_utc': now_utc.isoformat(), 'total_upcoming': len(predictions_out),
    'vip_high_confidence_count': sum(1 for p in predictions_out if p['is_vip_consensus']),
    'lineups_confirmed_count': sum(1 for p in predictions_out if p['lineup_confirmed']),
    'verified_picks_total': len(settled), 'verified_picks_won': won_cnt,
    'live_win_rate_pct': round((won_cnt / len(settled)) * 100, 1) if settled else 0.0
}

with open('predictions.json', 'w', encoding='utf-8') as f: json.dump({'stats': stats_out, 'matches': predictions_out}, f, ensure_ascii=False, indent=2)
with open('history.json', 'w', encoding='utf-8') as f: json.dump(history_list, f, ensure_ascii=False, indent=2)
with open('odds_history.json', 'w', encoding='utf-8') as f: json.dump(odds_hist, f, ensure_ascii=False, indent=2)
with open('odds_cache.json', 'w', encoding='utf-8') as f: json.dump(odds_cache, f, ensure_ascii=False)
print(f"✅ تم التحديث! مباريات: {len(predictions_out)} | تشكيلات مؤكدة: {stats_out['lineups_confirmed_count']} | الرصيد: {odds_cache.get('remaining_credits', '?')}")
