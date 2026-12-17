import pandas as pd, numpy as np, json
d = pd.read_parquet('data/daily_selected.parquet'); d=d[d.date<='2026-09-28']
P = d.pivot_table(index='date', columns='city', values='price').asfreq('D').ffill(limit=3)
S7 = P.rolling(7, min_periods=3).mean()
roles = d.drop_duplicates('city').set_index('city').role.to_dict()
COORD = {'Kolar':(13.14,78.13),'Chintamani':(13.40,78.06),'Madanapalli':(13.55,78.50),'Punganur':(13.37,78.58),'Palamaner':(13.20,78.75),
 'Mulakalacheruvu':(13.83,78.47),'Pimpalgaon Baswant':(20.17,73.99),'Narayangaon':(19.12,73.97),'Nashik':(20.00,73.79),
 'Bengaluru':(12.97,77.59),'Hyderabad':(17.39,78.49),'Mumbai':(19.08,72.88),'Pune':(18.52,73.86),'Kochi':(9.98,76.28),
 'Thiruvananthapuram':(8.52,76.94),'Coimbatore':(11.02,76.96),'Madurai':(9.93,78.12),'Nagpur':(21.15,79.09)}
EP = {'Oct 2024':('2024-09-12','2024-11-30'),'Aug 2025':('2025-05-01','2025-09-15'),'Dec 2025':('2025-10-01','2026-01-31'),'May 2026':('2026-03-15','2026-07-15')}
def hav(a,b):
    import math
    R=6371; la1,lo1=map(math.radians,a); la2,lo2=map(math.radians,b)
    h=math.sin((la2-la1)/2)**2+math.cos(la1)*math.cos(la2)*math.sin((lo2-lo1)/2)**2
    return 2*R*math.asin(math.sqrt(h))
out=[]
for name,(a,b) in EP.items():
    a=pd.Timestamp(a); b=pd.Timestamp(b)
    base = P.loc[max(a-pd.Timedelta(days=56),P.index.min()):a-pd.Timedelta(days=1)].median()
    win = S7.loc[a:b]
    for c in P:
        r = win[c]/base[c]
        hit = r[r>=1.5]
        peak = win[c].max()
        out.append(dict(episode=name, city=c, role=roles[c], baseline=round(base[c],1), peak=round(peak,1),
                        peak_ratio=round(peak/base[c],2), onset=hit.index.min() if len(hit) else pd.NaT))
E=pd.DataFrame(out)
for name,g in E.groupby('episode', sort=False):
    g=g.dropna(subset=['onset']).sort_values('onset')
    o=g.iloc[0]; t0=o.onset
    g['days_after_first']=(g.onset-t0).dt.days
    g['km_from_first']=g.city.map(lambda c: round(hav(COORD[o.city],COORD[c])))
    E.loc[g.index,'days_after_first']=g.days_after_first; E.loc[g.index,'km_from_first']=g.km_from_first
    print('\n==',name,'first:',o.city,t0.date(), ' n_hit',len(g),'/',P.shape[1])
    print(g[['city','role','baseline','peak','peak_ratio','onset','days_after_first','km_from_first']].to_string(index=False))
E.to_csv('data/episodes.csv',index=False)
json.dump(COORD, open('data/coords.json','w'))

E=pd.read_csv('data/episodes.csv')
print('\nAvg days after first spike, by city:')
print(E.groupby(['city','role']).days_after_first.mean().round(1).sort_values().to_string())
print(E.groupby('role').days_after_first.agg(['mean','median']).round(1))
