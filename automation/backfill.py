"""Backfill tomato prices + arrivals from the AGMARKNET 2.0 API (month by month) up to today,
then re-score. Same endpoint the MandiLens dataset was built from.

Usage (from repo root):  python automation/backfill.py            # from the day after the last stored date
                         python automation/backfill.py 2026-09-01  # from a given month
"""
import os, sys, time
from datetime import date
import pandas as pd, requests
sys.path.insert(0, os.path.dirname(__file__))
import update as u

BASE = 'https://api.agmarknet.gov.in/v1'
STATE_IDS = {'Andhra Pradesh': 2, 'Karnataka': 16, 'Kerala': 17, 'Maharashtra': 20, 'Tamil Nadu': 31, 'Telangana': 32}
TOMATO = 65
HDR = {'User-Agent': 'SabziRadar/0.1 (academic project; public AGMARKNET data)'}

def month_payload(state_id, year, month, tries=4):
    err = None
    for i in range(tries):
        try:
            r = requests.get(f'{BASE}/prices-and-arrivals/date-wise/specific-commodity', headers=HDR, timeout=60,
                             params={'year': year, 'month': month, 'includeExcel': 'false', 'stateId': state_id, 'commodityId': TOMATO})
            r.raise_for_status(); j = r.json()
            if j.get('success') is not True: raise RuntimeError('success!=true')
            return j
        except Exception as e:
            err = e; time.sleep(3 * (i + 1))
    raise RuntimeError(f'AGMARKNET failed for state {state_id} {year}-{month:02d}: {err}')

def num(v):
    try: return float(str(v).replace(',', ''))
    except Exception: return None

def parse(payload, state, start):
    rows = []
    for mk in payload.get('markets', []):
        city = u.match_city(state, str(mk.get('marketName', '')))
        if not city: continue
        for de in mk.get('dates', []):
            d = pd.to_datetime(de.get('arrivalDate'), format='%d/%m/%Y', errors='coerce')
            if pd.isna(d) or d < start or d > pd.Timestamp(date.today()): continue
            for v in de.get('data') or []:
                p = num(v.get('modalPrice'))
                if p and p > 0: rows.append(dict(city=city, date=d, price=p / 100.0, arr=num(v.get('arrivals')) or 0.0))
    return rows

if __name__ == '__main__':
    import os as _o
    risk_old = pd.read_csv(_o.path.join(u.DATA, 'risk_all_weeks.csv'), parse_dates=['date'])
    daily = pd.read_csv(_o.path.join(u.DATA, 'daily_prices.csv'), parse_dates=['date'])
    start = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else daily.date.max() + pd.Timedelta(days=1)
    today = pd.Timestamp(date.today()); rows = []
    months = pd.period_range(start, today, freq='M')
    for st, sid in STATE_IDS.items():
        for per in months:
            rows += parse(month_payload(sid, per.year, per.month), st, start); time.sleep(0.4)
        print(st, 'done, rows so far:', len(rows))
    new = pd.DataFrame(rows); print('new daily rows:', len(new), '| cities:', new.city.nunique() if len(new) else 0)
    d = u.append_daily(new); w = u.rebuild_weekly(d)
    R = u.score(w, risk_old); R.to_csv(_o.path.join(u.DATA, 'risk_all_weeks.csv'), index=False)
    print('risk_all_weeks now ends', R.date.max().date(), '| last daily price', d.date.max().date())
