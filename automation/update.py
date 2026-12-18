"""SabziRadar weekly auto-update.

1. fetch  : pull latest daily tomato prices from data.gov.in (AGMARKNET) for the 18 tracked markets
2. append : add them to app/data/daily_prices.csv, rebuild weekly_prices.csv
3. score  : re-score every week with the ALREADY-TRAINED model (app/data/model.json) -> risk_all_weeks.csv

The model is NOT retrained here. Run analysis/model.py by hand to retrain.
Needs env var DATA_GOV_API_KEY (free key from data.gov.in) for step 1.
Use `python update.py --score-only` to skip fetching.

Known approximations for weeks added by this script (the live price feed has no rain or arrivals):
  rain_recent4, rain_lag6_4, hub_arr_chg are set to 0 (= "normal"). Those weeks are flagged live_approx=1.
"""
import os, sys, json, argparse
import numpy as np, pandas as pd, requests

DATA = os.path.join(os.path.dirname(__file__), '..', 'app', 'data')
RESOURCE = '9ef84268-d588-465a-a308-a864a43d0070'   # data.gov.in "Current daily price of commodities, mandi"
# city -> (role, state, district, [lowercase substrings of the market name in the API])
CITY = {
 'Kolar': ('producer','Karnataka','Kolar',['kolar']), 'Chintamani': ('producer','Karnataka','Chikkaballapur',['chintamani']),
 'Madanapalli': ('producer','Andhra Pradesh','Annamayya',['madanapalli']), 'Punganur': ('producer','Andhra Pradesh','Annamayya',['punganur']),
 'Palamaner': ('producer','Andhra Pradesh','Chittor',['palamaner']), 'Mulakalacheruvu': ('producer','Andhra Pradesh','Annamayya',['mulakalacheruvu']),
 'Pimpalgaon Baswant': ('producer','Maharashtra','Nashik',['pimpalgaon']), 'Narayangaon': ('producer','Maharashtra','Pune',['narayangaon','junnar']),
 'Nashik': ('producer','Maharashtra','Nashik',['nasik','nashik']),
 'Bengaluru': ('consumer','Karnataka','Bengaluru',['binny']), 'Hyderabad': ('consumer','Telangana','Hyderabad',['bowenpally']),
 'Mumbai': ('consumer','Maharashtra','Mumbai',['mumbai']), 'Pune': ('consumer','Maharashtra','Pune',['pune']),
 'Kochi': ('consumer','Kerala','Ernakulam',['ernakulam']), 'Thiruvananthapuram': ('consumer','Kerala','Thiruvananthapuram',['chala']),
 'Coimbatore': ('consumer','Tamil Nadu','Coimbatore',['rspuram']), 'Madurai': ('consumer','Tamil Nadu','Madurai',['anna nagar']),
 'Nagpur': ('consumer','Maharashtra','Nagpur',['nagpur']),
}
SOUTH = ['Kolar','Chintamani','Madanapalli','Punganur','Palamaner']; WEST = ['Pimpalgaon Baswant','Narayangaon','Nashik']
REGION = {'Bengaluru':'S','Hyderabad':'S','Kochi':'S','Thiruvananthapuram':'S','Coimbatore':'S','Madurai':'S','Nagpur':'S','Mumbai':'W','Pune':'W'}
FEAT = ['own_chg1','own_chg2','own_vs_med','hub_chg1','hub_chg2','hub_vs_med','hub_arr_chg','rain_recent4','rain_lag6_4']

STATE_ALIAS = {'keralam': 'Kerala', 'kerala': 'Kerala'}   # the API now spells Kerala as "Keralam"

def norm_state(st):
    return STATE_ALIAS.get(st.strip().lower(), st.strip())

def match_city(state, market):
    state = norm_state(state); m = market.lower()
    for c, (_, st, _, keys) in CITY.items():
        if st == state and any(k in m for k in keys): return c
    return None

def api_get(params, tries=4):
    import time
    err = None
    for i in range(tries):
        try:
            r = requests.get(f'https://api.data.gov.in/resource/{RESOURCE}', params=params, timeout=45)
            r.raise_for_status(); return r.json()
        except requests.RequestException as e:
            err = e; time.sleep(3 * (i + 1))
    raise RuntimeError(f'data.gov.in did not respond after {tries} tries: {err}')

def pages(base, max_pages=40):
    off = 0
    for _ in range(max_pages):
        recs = api_get({**base, 'offset': off}).get('records', [])
        yield from recs
        if len(recs) < base['limit']: return
        off += base['limit']

def fetch(api_key):
    base = {'api-key': api_key, 'format': 'json', 'limit': 500}
    try:   # fast path: let the server filter by commodity only (state+commodity together is too slow)
        recs = list(pages({**base, 'filters[commodity]': 'Tomato'}))
    except RuntimeError as e:
        print('commodity-filter query failed, falling back to full download:', e)
        recs = [x for x in pages(base) if str(x.get('commodity', '')).lower() == 'tomato']
    recs = [x for x in recs if str(x.get('commodity', '')).lower() == 'tomato']
    rows = []
    for x in recs:
        c = match_city(x.get('state', ''), x.get('market', ''))
        if c and x.get('modal_price') not in (None, '', 'NA'):
            rows.append(dict(city=c, date=pd.to_datetime(x['arrival_date'], format='%d/%m/%Y'),
                             price=float(x['modal_price']) / 100.0))   # Rs/quintal -> Rs/kg
    print('tomato records from API:', len(recs), '| matched to your 18 markets:', len(rows))
    return pd.DataFrame(rows)

def append_daily(new):
    p = os.path.join(DATA, 'daily_prices.csv'); d = pd.read_csv(p, parse_dates=['date'])
    if len(new):
        agg = {'price': 'mean'}
        if 'arr' in new: agg['arr'] = 'sum'
        new = new.groupby(['city','date'], as_index=False).agg(agg)
        new['role'] = new.city.map(lambda c: CITY[c][0]); new['state'] = new.city.map(lambda c: CITY[c][1])
        new['district'] = new.city.map(lambda c: CITY[c][2])
        if 'arr' not in new: new['arr'] = np.nan
        d = pd.concat([d, new[d.columns]]).drop_duplicates(['city','date'], keep='first').sort_values(['city','date'])
        d.to_csv(p, index=False)
    return d

def rebuild_weekly(d):
    w = (d.set_index('date').groupby(['city','role','state','district'])
           .resample('W-SUN').agg({'price':'mean','arr':'sum'}).reset_index())
    w.loc[w.arr == 0, 'arr'] = np.nan
    old = pd.read_csv(os.path.join(DATA, 'weekly_prices.csv'), parse_dates=['date'])
    # keep original weekly values (incl. arrivals) for historic weeks; only add weeks after the last stored week
    w = pd.concat([old, w[w.date > old.date.max()]]).sort_values(['city','date'])
    w.to_csv(os.path.join(DATA, 'weekly_prices.csv'), index=False)
    return w

def score(w, risk_old):
    mdl = json.load(open(os.path.join(DATA, 'model.json')))
    P = w.pivot(index='date', columns='city', values='price').ffill(limit=2)
    A = w.pivot(index='date', columns='city', values='arr')
    # rain features: reuse stored values for historic weeks, 0 (= normal) for new weeks
    rain = {c: risk_old[risk_old.city == c].set_index('date')[['rain_recent4','rain_lag6_4']].reindex(P.index) for c in REGION}
    hub = {}
    for k, mk in [('S', SOUTH), ('W', WEST)]:
        lp = np.log(P[mk]).mean(axis=1); la = np.log(A[mk].sum(axis=1, min_count=1))
        hub[k] = pd.DataFrame({'hub_chg1': lp.diff(1), 'hub_chg2': lp.diff(2),
            'hub_vs_med': lp - lp.rolling(12, min_periods=6).median().shift(1),
            'hub_arr_chg': la - la.rolling(4, min_periods=2).mean().shift(1)})
    out = []
    for c, h in REGION.items():
        lp = np.log(P[c])
        f = pd.DataFrame({'own_chg1': lp.diff(1), 'own_chg2': lp.diff(2),
                          'own_vs_med': lp - lp.rolling(12, min_periods=6).median().shift(1)}).join(hub[h])
        f = f.join(rain[c]); f['live_approx'] = 0
        new = f.index > risk_old.date.max()
        f.loc[new, ['rain_recent4','rain_lag6_4']] = 0.0; f.loc[new, 'hub_arr_chg'] = f.loc[new, 'hub_arr_chg'].fillna(0.0); f.loc[new, 'live_approx'] = 1
        fut = pd.concat([lp.shift(-k) for k in range(1, 5)], axis=1).max(axis=1)
        f['y'] = ((fut - lp) >= np.log(1.3)).astype(float); f.loc[fut.isna() | lp.isna(), 'y'] = np.nan
        f['city'] = c; f['price'] = P[c]; out.append(f.reset_index().rename(columns={'index':'date'}))
    D = pd.concat(out).dropna(subset=FEAT)
    z = (D[FEAT].values - np.array(mdl['mean'])) / np.array(mdl['scale'])
    D['p'] = 1 / (1 + np.exp(-(z @ np.array(mdl['coef']) + mdl['intercept'])))
    return D[['date','city','price','y','p'] + FEAT + ['live_approx']]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--score-only', action='store_true'); a = ap.parse_args()
    risk_old = pd.read_csv(os.path.join(DATA, 'risk_all_weeks.csv'), parse_dates=['date'])
    if not a.score_only:
        key = os.environ.get('DATA_GOV_API_KEY')
        if not key: sys.exit('DATA_GOV_API_KEY not set')
        new = fetch(key); print('fetched rows:', len(new))
    else: new = pd.DataFrame()
    d = append_daily(new); w = rebuild_weekly(d)
    R = score(w, risk_old)
    R.to_csv(os.path.join(DATA, 'risk_all_weeks.csv'), index=False)
    print('risk_all_weeks now ends', R.date.max().date(), '| last daily price', d.date.max().date())
