import pandas as pd, numpy as np, json, glob, re
t = pd.read_parquet('data/tomato_raw.parquet')
t['date'] = pd.to_datetime(t['date'])
def norm(m):
    m = re.sub(r'\bAPMC\b', '', m); m = re.sub(r'\s+', ' ', m).strip(' ,')
    return m
t['mkt'] = t['market'].map(norm)
t['price_kg'] = t['representative_price'] / 100.0
# Mumbai "APMC Mumbai" -> "Mumbai"
print(t.groupby(['state','district','mkt']).size().sort_values(ascending=False).head(5))
t.to_parquet('data/tomato_norm.parquet')
# rainfall
rows=[]
for f in sorted(glob.glob('raw/rainfall_weeks/*.json')):
    j=json.load(open(f))
    for dist,v in j['districts'].items():
        rows.append(dict(start=j['start'], end=j['end'], district=dist, actual=v['actual'], normal=v['normal'], dev=v['deviation']))
r=pd.DataFrame(rows); r['start']=pd.to_datetime(r['start']); r['end']=pd.to_datetime(r['end'])
r.to_parquet('data/rain_weekly.parquet')
print(r.shape, r.start.min(), r.end.max(), r.district.nunique())
names=sorted(r.district.unique())
for k in ['Kolar','Chikka','Chittoor','Annamay','Nashik','Nasik','Pune','Bangalore','Bengaluru','Ananta','Tirupati','Kurnool','Ahmednagar','Ahilya']:
    print(k, [n for n in names if k.lower() in n.lower()])
